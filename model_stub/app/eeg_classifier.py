from __future__ import annotations

import io
import logging
import os
import pickle
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import boto3
import httpx
import numpy as np
import pandas as pd
from scipy.signal import butter, coherence, sosfiltfilt, welch

logger = logging.getLogger(__name__)


Role = Literal["raw", "baseline", "a", "b"]


@dataclass(frozen=True)
class FileRef:
    role: Role
    local_path: str | None = None
    download_url: str | None = None
    filename: str | None = None


@dataclass(frozen=True)
class PredictResult:
    pred_label: str
    proba: list[float]


class EEGClassifierService:
    """
    Классификатор REST vs ARITHMETIC на основе спектральных/темпоральных/связностных признаков
    и нормализации внутри субъекта (WSN), перенесённый из исследовательных скриптов.

    Артефакт модели хранится в pickle и содержит:
    - model (sklearn classifier с predict/predict_proba)
    - scaler (StandardScaler)
    - population_mean (вектор признаков для режима «один файл»)
    """

    FS: int = 500
    BANDS: dict[str, tuple[int, int]] = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
    }

    FRONTAL: list[int] = [0, 1, 2, 3, 4, 5, 16]
    CENTRAL: list[int] = [8, 9, 17]
    PARIETAL: list[int] = [12, 13, 18]
    OCCIPITAL: list[int] = [14, 15]
    TEMPORAL: list[int] = [6, 7, 10, 11]
    ASYM_PAIRS: list[tuple[int, int]] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (12, 13),
        (14, 15),
    ]

    def __init__(self, artifact_path: str | None = None) -> None:
        self._artifact_path = artifact_path or os.getenv(
            "EEG_MODEL_ARTIFACT_PATH", "/app/eeg_weight.pkl"
        )
        self._artifact: dict[str, Any] | None = None

    def _load_artifact(self) -> dict[str, Any]:
        if self._artifact is not None:
            return self._artifact

        path = self._artifact_path
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"EEG model artifact not found at {path}. "
                "Set EEG_MODEL_ARTIFACT_PATH or mount the file into container."
            )
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, dict):
            raise TypeError("EEG model artifact must be a dict")
        # Поддерживаем два формата артефакта:
        # 1) {"model": ..., "scaler": ..., "population_mean": ...}
        # 2) {"pipeline": sklearn.Pipeline(...), "population_mean": ...}
        if "population_mean" not in obj:
            raise KeyError("EEG model artifact missing key: population_mean")
        if "pipeline" not in obj:
            for key in ("model", "scaler"):
                if key not in obj:
                    raise KeyError(f"EEG model artifact missing key: {key}")
        self._artifact = obj
        return obj

    async def _read_csv_matrix(self, ref: FileRef) -> np.ndarray:
        if ref.local_path:
            try:
                return pd.read_csv(ref.local_path, header=None, dtype=np.float32).values
            except FileNotFoundError:
                # local_path часто указывает на ФС другого контейнера (konvertor),
                # поэтому в таком случае падаем назад на download_url.
                if not ref.download_url:
                    raise
        if ref.download_url:
            # Если это S3 gateway (SeaweedFS) и он требует подписи — HTTP GET даст 403.
            # В таком случае пробуем прочитать объект через boto3 (S3 API) по bucket/key из URL.
            try:
                from urllib.parse import urlparse

                parsed = urlparse(ref.download_url)
                if parsed.scheme and parsed.netloc and parsed.path:
                    path = parsed.path.lstrip("/")
                    bucket, _, key = path.partition("/")
                    if bucket and key:
                        endpoint_url = (os.getenv("AWS_S3_ENDPOINT_URL") or "").strip()
                        if endpoint_url:
                            p2 = urlparse(endpoint_url)
                            host = p2.hostname or ""
                            if (not p2.scheme) or (not p2.netloc) or ("_" in host):
                                endpoint_url = ""
                        if not endpoint_url:
                            endpoint_url = f"{parsed.scheme}://{parsed.netloc}"

                        access = (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()
                        secret = (os.getenv("AWS_SECRET_ACCESS_KEY") or "").strip()
                        if access and secret:
                            s3 = boto3.client(
                                "s3",
                                endpoint_url=endpoint_url,
                                aws_access_key_id=access,
                                aws_secret_access_key=secret,
                            )
                            obj = s3.get_object(Bucket=bucket, Key=key)
                            data = obj["Body"].read()
                            buf = io.BytesIO(data)
                            return pd.read_csv(buf, header=None, dtype=np.float32).values
            except Exception:
                # Если S3-путь не распарсили/не смогли скачать — падаем назад на HTTP.
                pass
        if ref.download_url:
            timeout = httpx.Timeout(120.0, connect=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.get(ref.download_url)
                r.raise_for_status()
                buf = io.BytesIO(r.content)
                return pd.read_csv(buf, header=None, dtype=np.float32).values
        raise ValueError("FileRef must contain either local_path or download_url")

    def _bandpass(self, data: np.ndarray, lo: int, hi: int, order: int = 4) -> np.ndarray:
        sos = butter(order, [lo, hi], btype="band", fs=self.FS, output="sos")
        return sosfiltfilt(sos, data, axis=0)

    def _compute_psd(self, data: np.ndarray, nperseg: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        n = int(data.shape[0])
        nper = max(8, min(int(nperseg), n))
        nover = min(nper // 2, max(0, nper - 1))
        freqs, psd = welch(
            data,
            fs=self.FS,
            nperseg=nper,
            noverlap=nover,
            axis=0,
        )
        return freqs, psd

    def _band_power(self, psd: np.ndarray, freqs: np.ndarray, lo: int, hi: int) -> np.ndarray:
        mask = (freqs >= lo) & (freqs <= hi)
        return psd[mask].mean(axis=0)

    def _extract_spectral_features(self, data: np.ndarray) -> np.ndarray:
        freqs, psd = self._compute_psd(data)
        total = psd.sum(axis=0) + 1e-10
        feats: list[float] = []
        bp: dict[str, np.ndarray] = {}

        for name, (lo, hi) in self.BANDS.items():
            power = self._band_power(psd, freqs, lo, hi)
            rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
            bp[name] = power
            feats.extend(rel.tolist())
            for indices in (self.FRONTAL, self.CENTRAL, self.PARIETAL, self.OCCIPITAL, self.TEMPORAL):
                feats.append(float(rel[indices].mean()))

        a, b, t, d = bp["alpha"], bp["beta"], bp["theta"], bp["delta"]
        feats.extend((a / (b + 1e-10)).tolist())
        feats.extend((t / (b + 1e-10)).tolist())
        feats.extend((t / (a + 1e-10)).tolist())
        feats.extend(((a + t) / (b + d + 1e-10)).tolist())
        feats.extend((a / (a + b + t + d + 1e-10)).tolist())

        for power in bp.values():
            for l, r in self.ASYM_PAIRS:
                feats.append(float(np.log(power[r] + 1e-10) - np.log(power[l] + 1e-10)))

        psd_norm = psd / (psd.sum(axis=0, keepdims=True) + 1e-10)
        entropy = -(psd_norm * np.log2(psd_norm + 1e-10)).sum(axis=0)
        feats.extend(entropy.tolist())

        a_mask = (freqs >= 7) & (freqs <= 14)
        if int(a_mask.sum()) > 0:
            peak_f = freqs[a_mask][psd[a_mask].argmax(axis=0)]
            feats.extend(peak_f.tolist())

        return np.asarray(feats, dtype=np.float32)

    def _extract_temporal_features(self, data: np.ndarray, seg_sec: int = 5) -> np.ndarray:
        seg_len = int(seg_sec * self.FS)
        n_segs = data.shape[0] // seg_len
        seg_feats: list[list[float]] = []

        for i in range(n_segs):
            seg = data[i * seg_len : (i + 1) * seg_len]
            freqs, psd = self._compute_psd(seg, nperseg=min(512, seg_len))
            total = psd.sum(axis=0) + 1e-10
            sf: list[float] = []
            for lo, hi in self.BANDS.values():
                rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
                sf.extend(rel.tolist())
            seg_feats.append(sf)

        if not seg_feats:
            return np.zeros((4 * 19 * 4,), dtype=np.float32)

        seg_arr = np.asarray(seg_feats, dtype=np.float32)  # (n_segs, n_feat)
        feats = np.concatenate(
            [
                seg_arr.mean(axis=0),
                seg_arr.std(axis=0),
                seg_arr[-1] - seg_arr[0],
                seg_arr.max(axis=0) - seg_arr.min(axis=0),
            ]
        )
        return feats.astype(np.float32)

    def _extract_connectivity_features(self, data: np.ndarray) -> np.ndarray:
        feats: list[float] = []
        key_pairs = [
            (2, 3),
            (12, 13),
            (14, 15),
            (2, 12),
            (3, 13),
            (16, 18),
            (0, 14),
            (1, 15),
            (8, 12),
            (9, 13),
        ]
        for i, j in key_pairs:
            n = int(data.shape[0])
            nper = max(8, min(512, n))
            f, coh = coherence(data[:, i], data[:, j], fs=self.FS, nperseg=nper)
            for lo, hi in self.BANDS.values():
                mask = (f >= lo) & (f <= hi)
                if int(mask.sum()) > 0:
                    feats.append(float(coh[mask].mean()))

        alpha_data = self._bandpass(data, 8, 13)
        cov = np.cov(alpha_data.T)
        eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        feats.extend([float(x) for x in eigvals[:5]])
        feats.append(float(eigvals[0] / (eigvals.sum() + 1e-10)))
        return np.asarray(feats, dtype=np.float32)

    def _extract_all_features(self, data: np.ndarray) -> np.ndarray:
        f1 = self._extract_spectral_features(data)
        f2 = self._extract_temporal_features(data)
        f3 = self._extract_connectivity_features(data)
        feats = np.concatenate([f1, f2, f3])
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _predict_from_features(self, feats: np.ndarray) -> PredictResult:
        art = self._load_artifact()
        if "pipeline" in art:
            pipe = art["pipeline"]
            X = feats.reshape(1, -1)
            pred = int(pipe.predict(X)[0])
            proba = pipe.predict_proba(X)[0].tolist()
        else:
            X = art["scaler"].transform(feats.reshape(1, -1))
            pred = int(art["model"].predict(X)[0])
            proba = art["model"].predict_proba(X)[0].tolist()
        label_map = {0: "REST", 1: "ARITHMETIC"}
        return PredictResult(pred_label=label_map.get(pred, str(pred)), proba=proba)

    def predict_from_wsn_features(self, feats_wsn: np.ndarray) -> PredictResult:
        """
        Вход уже нормализован WSN (611 признаков), как в обучении `feature_set=Within-subj norm`.
        """
        feats = np.nan_to_num(feats_wsn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return self._predict_from_features(feats)

    async def predict_single(self, ref: FileRef) -> PredictResult:
        art = self._load_artifact()
        data = await self._read_csv_matrix(ref)
        feats = self._extract_all_features(data)
        feats = feats - np.asarray(art["population_mean"], dtype=np.float32)
        return self._predict_from_features(feats)

    async def predict_pair(self, refs: Sequence[FileRef]) -> dict[str, PredictResult]:
        if len(refs) != 2:
            raise ValueError("predict_pair expects exactly 2 files")
        a, b = refs[0], refs[1]
        data_a = await self._read_csv_matrix(a)
        data_b = await self._read_csv_matrix(b)
        feat_a = self._extract_all_features(data_a)
        feat_b = self._extract_all_features(data_b)
        subj_mean = (feat_a + feat_b) / 2.0
        res_a = self._predict_from_features(feat_a - subj_mean)
        res_b = self._predict_from_features(feat_b - subj_mean)
        return {a.role: res_a, b.role: res_b}

    async def predict_sliding_single(
        self,
        ref: FileRef,
        *,
        window_sec: int = 20,
        stride_sec: int = 1,
        smooth: int = 5,
        min_window_sec: int = 15,
    ) -> dict[str, Any]:
        """
        Скользящее окно для одного CSV: извлекаем признаки по окнам и нормализуем как в single-file режиме
        (вычитанием population_mean), чтобы получить timeline вероятностей для фронта.

        Важно: window_sec < 15с может "ломать" temporal-features (они строятся из сегментов по 5с),
        поэтому принудительно валидируем минимальную длину окна.
        """
        if int(window_sec) < int(min_window_sec):
            raise ValueError(f"window_sec must be >= {min_window_sec}")
        if int(stride_sec) <= 0:
            raise ValueError("stride_sec must be > 0")
        if int(smooth) < 0:
            raise ValueError("smooth must be >= 0")

        art = self._load_artifact()
        data = await self._read_csv_matrix(ref)

        T = int(data.shape[0])
        fs = int(self.FS)
        window_samples = int(window_sec * fs)
        stride_samples = int(stride_sec * fs)
        if T < window_samples:
            raise ValueError(f"Target file too short: {T / fs:.1f}s < window {window_sec}s")

        n_windows = (T - window_samples) // stride_samples + 1
        labels = {0: "REST", 1: "ARITHMETIC"}

        pop_mean = np.asarray(art["population_mean"], dtype=np.float32)
        timeline: list[dict[str, Any]] = []
        p_arith_vals: list[float] = []

        for i in range(n_windows):
            start = i * stride_samples
            end = start + window_samples
            window = data[start:end]
            feats = self._extract_all_features(window)
            feats = feats - pop_mean
            r = self._predict_from_features(feats)

            p_rest = float(r.proba[0]) if len(r.proba) > 0 else 0.0
            p_arith = float(r.proba[1]) if len(r.proba) > 1 else 0.0
            pred_int = 1 if r.pred_label == "ARITHMETIC" else 0

            p_arith_vals.append(p_arith)
            timeline.append(
                {
                    "idx": i,
                    "t_start": start / fs,
                    "t_end": end / fs,
                    "t_center": (start + window_samples / 2) / fs,
                    "p_rest": p_rest,
                    "p_arith": p_arith,
                    "pred": labels.get(pred_int, r.pred_label),
                    "pred_int": pred_int,
                    "confidence": float(max(p_rest, p_arith)),
                }
            )

        if smooth and smooth > 1 and timeline:
            p = np.asarray([t["p_arith"] for t in timeline], dtype=np.float32)
            kernel = np.ones(int(smooth), dtype=np.float32) / float(smooth)
            p_s = np.convolve(p, kernel, mode="same")
            for t, ps in zip(timeline, p_s):
                t["p_arith_smooth"] = float(ps)
                t["p_rest_smooth"] = float(1.0 - float(ps))

        p_arr = np.asarray(p_arith_vals, dtype=np.float32)
        mean_p = float(p_arr.mean()) if p_arr.size else 0.0
        summary = {
            "mean_p_arith": mean_p,
            "median_p_arith": float(np.median(p_arr)) if p_arr.size else 0.0,
            "max_p_arith": float(p_arr.max()) if p_arr.size else 0.0,
            "min_p_arith": float(p_arr.min()) if p_arr.size else 0.0,
            "fraction_arith": float((p_arr > 0.5).mean()) if p_arr.size else 0.0,
            "overall_verdict": "ARITHMETIC" if mean_p > 0.5 else "REST",
        }

        return {
            "sample_rate": fs,
            "window_sec": int(window_sec),
            "stride_sec": int(stride_sec),
            "smooth": int(smooth),
            "n_windows": int(len(timeline)),
            "target_duration": float(T / fs),
            "summary": summary,
            "timeline": timeline,
        }

