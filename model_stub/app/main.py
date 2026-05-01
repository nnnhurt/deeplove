from __future__ import annotations

import logging
import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from starlette.requests import Request
from starlette.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import make_asgi_app
from prometheus_client import Counter, Histogram

from .model_mock import MockInferenceService
from .eeg_classifier import EEGClassifierService, FileRef
import numpy as np
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Model stub (mock)", version="0.1.0")
app.mount("/metrics", make_asgi_app())
app.mount("/metrics/", make_asgi_app())

_service = MockInferenceService()
_eeg = EEGClassifierService()

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "HTTP запросы (кол-во) по сервису/эндпоинту/коду ответа",
    labelnames=("service", "method", "path", "status"),
)
HTTP_REQUEST_SECONDS = Histogram(
    "http_request_seconds",
    "Время обработки HTTP запросов (секунды)",
    labelnames=("service", "method", "path"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0),
)

EEG_INFER_SECONDS = Histogram(
    "eeg_infer_seconds",
    "Время выполнения классификации (секунды) в model_stub",
    labelnames=("mode",),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0),
)

@app.middleware("http")
async def _prom_middleware(request: Request, call_next) -> Response:
    # Берём "шаблон" пути, чтобы не плодить кардинальность.
    route = request.scope.get("route")
    path = getattr(route, "path", None) or request.url.path
    method = request.method
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Для исключений фиксируем как 500 и пробрасываем дальше.
        HTTP_REQUESTS_TOTAL.labels(
            service="model_stub",
            method=method,
            path=path,
            status="500",
        ).inc()
        HTTP_REQUEST_SECONDS.labels(
            service="model_stub",
            method=method,
            path=path,
        ).observe(time.perf_counter() - t0)
        raise
    HTTP_REQUESTS_TOTAL.labels(
        service="model_stub",
        method=method,
        path=path,
        status=str(response.status_code),
    ).inc()
    HTTP_REQUEST_SECONDS.labels(
        service="model_stub",
        method=method,
        path=path,
    ).observe(time.perf_counter() - t0)
    return response


def get_service() -> MockInferenceService:
    """Экспорт для тестов (patch внутреннего `_net`)."""
    return _service


class InferRequest(BaseModel):
    """Те же поля, что публикует konvertor в RabbitMQ (+ опциональные)."""

    event: str | None = None
    file_id: str | None = None
    csv_filename: str | None = None
    local_path: str | None = None
    original_name: str | None = None
    converted: bool | None = None
    is_csv: bool | None = None
    download_url: str | None = None
    # При одиночном файле konvertor может передать нормализованные признаки сразу
    features_wsn: list[float] | None = None
    n_features: int | None = None
    # Новый формат: пара файлов в одном JSON
    pair_id: str | None = None
    files: list[dict[str, Any]] | None = None

    model_config = {"extra": "allow"}


class InferResponse(BaseModel):
    mock: bool = True
    file_id: str | None = None
    download_url: str | None = None
    model_raw: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


class SlidingRequest(BaseModel):
    file_id: str | None = None
    local_path: str | None = None
    download_url: str | None = None
    csv_filename: str | None = None
    original_name: str | None = None
    window_sec: int = Field(default=20, ge=1)
    stride_sec: int = Field(default=1, ge=1)
    smooth: int = Field(default=5, ge=0)

    model_config = {"extra": "allow"}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "model_stub"}


@app.post("/v1/infer", response_model=InferResponse)
async def infer(body: InferRequest) -> dict[str, Any]:
    payload = body.model_dump(exclude_none=True)
    labels = {0: "REST", 1: "ARITHMETIC"}

    def _proba_dict(proba: list[float]) -> dict[str, float]:
        # Порядок классов в sklearn соответствует model.classes_ (обычно [0, 1]).
        if len(proba) != 2:
            return {f"class_{i}": float(p) for i, p in enumerate(proba)}
        return {labels[0]: float(proba[0]), labels[1]: float(proba[1])}

    # 1) Если пришёл payload с парой файлов — считаем реальной моделью.
    if payload.get("files"):
        t0 = time.perf_counter()
        files = payload.get("files") or []
        try:
            refs: list[FileRef] = []
            for f in files:
                refs.append(
                    FileRef(
                        role=str(f.get("role") or "raw"),  # type: ignore[arg-type]
                        local_path=f.get("local_path"),
                        download_url=f.get("download_url"),
                        filename=f.get("csv_filename") or f.get("original_name"),
                    )
                )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid files payload: {e}")

        if len(refs) != 2:
            raise HTTPException(status_code=400, detail="files must contain exactly 2 items")

        try:
            logger.info(
                "eeg classify pair pair_id=%s roles=%s",
                payload.get("pair_id"),
                [r.role for r in refs],
            )
            # Если konvertor уже посчитал WSN-нормализованные признаки — используем их напрямую.
            feats0 = files[0].get("features_wsn") if isinstance(files[0], dict) else None
            feats1 = files[1].get("features_wsn") if isinstance(files[1], dict) else None
            if isinstance(feats0, list) and isinstance(feats1, list):
                r0 = _eeg.predict_from_wsn_features(np.asarray(feats0, dtype=np.float32))
                r1 = _eeg.predict_from_wsn_features(np.asarray(feats1, dtype=np.float32))
                results = {refs[0].role: r0, refs[1].role: r1}
            else:
                results = await _eeg.predict_pair(refs)
            EEG_INFER_SECONDS.labels(mode="pair").observe(time.perf_counter() - t0)
            logger.info(
                "eeg pair результат pair_id=%s results=%s",
                payload.get("pair_id"),
                {role: {"pred": r.pred_label, "proba": r.proba} for role, r in results.items()},
            )
            return {
                "mock": False,
                "file_id": payload.get("pair_id"),
                "download_url": None,
                "model_raw": {
                    "pair_id": payload.get("pair_id"),
                    "results": {
                        role: {"pred": r.pred_label, "proba": _proba_dict(r.proba)}
                        for role, r in results.items()
                    },
                },
                "note": "EEG classifier: paired mode",
            }
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except httpx.HTTPStatusError as e:
            status = e.response.status_code if e.response is not None else 500
            # 4xx при скачивании данных — постоянная проблема (пропал файл/неверный URL)
            # пусть consumer не ретраит бесконечно.
            code = 400 if 400 <= int(status) < 500 else 503
            raise HTTPException(status_code=code, detail=str(e))
        except Exception as e:
            logger.exception("EEG pair classification failed")
            raise HTTPException(status_code=500, detail=str(e))

    # 2) Если пришёл одиночный файл — пробуем реальной моделью, если есть download_url/local_path.
    if payload.get("features_wsn"):
        t0 = time.perf_counter()
        feats = payload.get("features_wsn")
        if not isinstance(feats, list):
            raise HTTPException(status_code=400, detail="features_wsn must be a list")
        try:
            r = _eeg.predict_from_wsn_features(np.asarray(feats, dtype=np.float32))
            EEG_INFER_SECONDS.labels(mode="features_wsn").observe(time.perf_counter() - t0)
            logger.info(
                "eeg single результат (features_wsn) file_id=%s pred=%s proba=%s n_features=%s",
                payload.get("file_id"),
                r.pred_label,
                r.proba,
                len(feats),
            )
            return {
                "mock": False,
                "file_id": payload.get("file_id"),
                "download_url": payload.get("download_url"),
                "model_raw": {"pred": r.pred_label, "proba": _proba_dict(r.proba)},
                "note": "EEG classifier: features_wsn mode",
            }
        except Exception as e:
            logger.exception("EEG features_wsn classification failed")
            raise HTTPException(status_code=500, detail=str(e))

    if payload.get("download_url") or payload.get("local_path"):
        t0 = time.perf_counter()
        try:
            ref = FileRef(
                role="raw",
                local_path=payload.get("local_path"),
                download_url=payload.get("download_url"),
                filename=payload.get("csv_filename") or payload.get("original_name"),
            )
            logger.info("eeg classify single file_id=%s", payload.get("file_id"))
            r = await _eeg.predict_single(ref)
            EEG_INFER_SECONDS.labels(mode="csv").observe(time.perf_counter() - t0)
            logger.info(
                "eeg single результат (csv) file_id=%s pred=%s proba=%s",
                payload.get("file_id"),
                r.pred_label,
                r.proba,
            )
            return {
                "mock": False,
                "file_id": payload.get("file_id"),
                "download_url": payload.get("download_url"),
                "model_raw": {"pred": r.pred_label, "proba": _proba_dict(r.proba)},
                "note": "EEG classifier: single-file mode",
            }
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except httpx.HTTPStatusError as e:
            status = e.response.status_code if e.response is not None else 500
            code = 400 if 400 <= int(status) < 500 else 503
            raise HTTPException(status_code=code, detail=str(e))
        except Exception as e:
            logger.exception("EEG single classification failed")
            raise HTTPException(status_code=500, detail=str(e))

    # 3) Совместимость: старый мок, если ничего не пришло для реальной модели.
    if os.getenv("MOCK_STUB_DISABLED", "").lower() in ("1", "true", "yes"):
        raise HTTPException(status_code=503, detail="Mock service disabled for testing")
    logger.info("mock infer request file_id=%s", payload.get("file_id"))
    return _service.infer(payload)


@app.post("/v1/infer-sliding")
async def infer_sliding(body: SlidingRequest) -> dict[str, Any]:
    payload = body.model_dump(exclude_none=True)
    if not payload.get("download_url") and not payload.get("local_path"):
        raise HTTPException(status_code=400, detail="download_url or local_path required")

    window_sec = int(payload.get("window_sec") or 20)
    stride_sec = int(payload.get("stride_sec") or 1)
    smooth = int(payload.get("smooth") or 0)
    if window_sec < 15:
        raise HTTPException(status_code=400, detail="window_sec must be >= 15")

    t0 = time.perf_counter()
    try:
        ref = FileRef(
            role="raw",
            local_path=payload.get("local_path"),
            download_url=payload.get("download_url"),
            filename=payload.get("csv_filename") or payload.get("original_name"),
        )
        res = await _eeg.predict_sliding_single(
            ref,
            window_sec=window_sec,
            stride_sec=stride_sec,
            smooth=smooth,
        )
        EEG_INFER_SECONDS.labels(mode="sliding").observe(time.perf_counter() - t0)
        logger.info(
            "eeg sliding результат file_id=%s win=%s stride=%s smooth=%s n_windows=%s mean_p_arith=%.3f",
            payload.get("file_id"),
            window_sec,
            stride_sec,
            smooth,
            res.get("n_windows"),
            float((res.get("summary") or {}).get("mean_p_arith") or 0.0),
        )
        return {
            "mock": False,
            "file_id": payload.get("file_id"),
            "download_url": payload.get("download_url"),
            "model_raw": res,
            "note": "EEG classifier: sliding-window mode",
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else 500
        code = 400 if 400 <= int(status) < 500 else 503
        raise HTTPException(status_code=code, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("EEG sliding inference failed")
        raise HTTPException(status_code=500, detail=str(e))


def get_service() -> MockInferenceService:
    """Для тестов: подмена через patch."""
    return _service
