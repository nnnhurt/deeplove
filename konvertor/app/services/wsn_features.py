from __future__ import annotations

import numpy as np
from scipy.signal import butter, coherence, sosfiltfilt, welch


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


def _bandpass(data: np.ndarray, lo: int, hi: int, fs: int = FS, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


def _compute_psd(data: np.ndarray, fs: int = FS, nperseg: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    n = int(data.shape[0])
    nper = max(8, min(int(nperseg), n))
    nover = min(nper // 2, max(0, nper - 1))
    return welch(data, fs=fs, nperseg=nper, noverlap=nover, axis=0)


def _band_power(psd: np.ndarray, freqs: np.ndarray, lo: int, hi: int) -> np.ndarray:
    mask = (freqs >= lo) & (freqs <= hi)
    return psd[mask].mean(axis=0)


def extract_spectral_features(data: np.ndarray, fs: int = FS) -> np.ndarray:
    freqs, psd = _compute_psd(data, fs)
    total = psd.sum(axis=0) + 1e-10

    feats: list[float] = []
    bp: dict[str, np.ndarray] = {}

    for name, (lo, hi) in BANDS.items():
        power = _band_power(psd, freqs, lo, hi)
        rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
        bp[name] = power

        feats.extend(rel.tolist())  # 19
        for indices in (FRONTAL, CENTRAL, PARIETAL, OCCIPITAL, TEMPORAL):
            feats.append(float(rel[indices].mean()))  # 5 per band

    a, b, t, d = bp["alpha"], bp["beta"], bp["theta"], bp["delta"]
    feats.extend((a / (b + 1e-10)).tolist())
    feats.extend((t / (b + 1e-10)).tolist())
    feats.extend((t / (a + 1e-10)).tolist())
    feats.extend(((a + t) / (b + d + 1e-10)).tolist())
    feats.extend((a / (a + b + t + d + 1e-10)).tolist())

    for power in bp.values():
        for l, r in ASYM_PAIRS:
            feats.append(float(np.log(power[r] + 1e-10) - np.log(power[l] + 1e-10)))

    psd_norm = psd / (psd.sum(axis=0, keepdims=True) + 1e-10)
    entropy = -(psd_norm * np.log2(psd_norm + 1e-10)).sum(axis=0)
    feats.extend(entropy.tolist())

    a_mask = (freqs >= 7) & (freqs <= 14)
    if int(a_mask.sum()) > 0:
        peak_f = freqs[a_mask][psd[a_mask].argmax(axis=0)]
        feats.extend(peak_f.tolist())

    return np.asarray(feats, dtype=np.float32)


def extract_temporal_features(data: np.ndarray, fs: int = FS, seg_sec: int = 5) -> np.ndarray:
    seg_len = int(seg_sec * fs)
    n_segs = data.shape[0] // seg_len
    seg_feats: list[list[float]] = []

    for i in range(n_segs):
        seg = data[i * seg_len : (i + 1) * seg_len]
        freqs, psd = _compute_psd(seg, fs, nperseg=min(512, seg_len))
        total = psd.sum(axis=0) + 1e-10
        sf: list[float] = []
        for lo, hi in BANDS.values():
            rel = psd[(freqs >= lo) & (freqs <= hi)].sum(axis=0) / total
            sf.extend(rel.tolist())
        seg_feats.append(sf)

    if not seg_feats:
        return np.zeros((4 * 19 * 4,), dtype=np.float32)

    seg_arr = np.asarray(seg_feats, dtype=np.float32)
    feats = np.concatenate(
        [
            seg_arr.mean(axis=0),
            seg_arr.std(axis=0),
            seg_arr[-1] - seg_arr[0],
            seg_arr.max(axis=0) - seg_arr.min(axis=0),
        ]
    )
    return feats.astype(np.float32)


def extract_connectivity_features(data: np.ndarray, fs: int = FS) -> np.ndarray:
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
    n = int(data.shape[0])
    nper = max(8, min(512, n))

    for i, j in key_pairs:
        f, coh = coherence(data[:, i], data[:, j], fs=fs, nperseg=nper)
        for lo, hi in BANDS.values():
            mask = (f >= lo) & (f <= hi)
            if int(mask.sum()) > 0:
                feats.append(float(coh[mask].mean()))

    alpha_data = _bandpass(data, 8, 13, fs)
    cov = np.cov(alpha_data.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    feats.extend([float(x) for x in eigvals[:5]])
    feats.append(float(eigvals[0] / (eigvals.sum() + 1e-10)))

    return np.asarray(feats, dtype=np.float32)


def extract_all_features(data: np.ndarray, fs: int = FS) -> np.ndarray:
    f1 = extract_spectral_features(data, fs)
    f2 = extract_temporal_features(data, fs)
    f3 = extract_connectivity_features(data, fs)
    feats = np.concatenate([f1, f2, f3])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def within_subject_normalize_pair(feat_a: np.ndarray, feat_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    subj_mean = (feat_a + feat_b) / 2.0
    return (feat_a - subj_mean).astype(np.float32), (feat_b - subj_mean).astype(np.float32)

