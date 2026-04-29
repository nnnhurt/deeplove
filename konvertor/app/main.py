import logging
import os
import uuid
import time
from typing import Any, Optional

import aiofiles
import numpy as np
import pandas as pd
import numpy.typing as npt
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import make_asgi_app
from prometheus_client import Counter, Histogram
from starlette.requests import Request
from starlette.responses import Response

from .messaging.rabbitmq import publish_converted_file_event
from .services.file_service import FileService
from .services.s3_storage import S3Storage
from .services.wsn_features import extract_all_features, within_subject_normalize_pair
from .utils.validators import validate_and_convert

logger = logging.getLogger(__name__)

app = FastAPI(title="File Converter Service", version="1.0.0")
app.mount("/metrics", make_asgi_app())
app.mount("/metrics/", make_asgi_app())

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "HTTP запросы (кол-во) по сервису/эндпоинту/коду ответа",
    labelnames=("service", "method", "path", "status"),
)
HTTP_REQUEST_SECONDS = Histogram(
    "http_request_seconds",
    "Время обработки HTTP запросов (секунды)",
    labelnames=("service", "method", "path"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0, 15.0, 30.0),
)

@app.middleware("http")
async def _prom_middleware(request: Request, call_next) -> Response:
    route = request.scope.get("route")
    path = getattr(route, "path", None) or request.url.path
    method = request.method
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        HTTP_REQUESTS_TOTAL.labels(
            service="konvertor",
            method=method,
            path=path,
            status="500",
        ).inc()
        HTTP_REQUEST_SECONDS.labels(
            service="konvertor",
            method=method,
            path=path,
        ).observe(time.perf_counter() - t0)
        raise
    HTTP_REQUESTS_TOTAL.labels(
        service="konvertor",
        method=method,
        path=path,
        status=str(response.status_code),
    ).inc()
    HTTP_REQUEST_SECONDS.labels(
        service="konvertor",
        method=method,
        path=path,
    ).observe(time.perf_counter() - t0)
    return response

# Создаем директорию для временных файлов
TEMP_DIR = "/tmp/converter"
os.makedirs(TEMP_DIR, exist_ok=True)

file_service = FileService(TEMP_DIR)
s3_storage: S3Storage | None = None


def _load_population_mean() -> np.ndarray | None:
    """
    Для сценария «один файл»: нормализуем признаки по population_mean из артефакта.
    Артефакт передаётся через volume и переменную EEG_MODEL_ARTIFACT_PATH.
    """
    path = (os.getenv("EEG_POPULATION_MEAN_PATH") or "/app/population_mean.npy").strip()
    if not os.path.isfile(path):
        return None
    try:
        arr: npt.NDArray[np.floating] = np.load(path)
        return np.asarray(arr, dtype=np.float32).reshape(-1)
    except Exception:
        logger.exception("Не удалось загрузить population_mean.npy")
        return None


POPULATION_MEAN = _load_population_mean()


@app.on_event("startup")
async def _startup() -> None:
    global s3_storage
    try:
        s3_storage = S3Storage()
        logger.info("S3 storage configured bucket=%s", s3_storage.bucket)
    except Exception:
        s3_storage = None
        logger.warning("S3 storage not configured; will not upload to S3", exc_info=True)

@app.get("/health")
async def health_check():
    """Проверка работоспособности сервиса"""
    return {"status": "healthy"}

@app.post("/convert-to-csv")
async def convert_to_csv(
    file: UploadFile = File(...),
    original_filename: Optional[str] = Form(None),
    source_record_id: Optional[str] = Form(None),
):
    """
    Конвертирует файл в CSV если необходимо
    
    Args:
        file: Загруженный файл
        original_filename: Оригинальное имя файла
    
    Returns:
        dict: С информацией о конвертированном файле
    """
    try:
        # Сохраняем загруженный файл временно
        file_id = (source_record_id or "").strip() or str(uuid.uuid4())
        temp_file_path = os.path.join(TEMP_DIR, f"{file_id}_{file.filename}")
        
        async with aiofiles.open(temp_file_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
        
        # Проверяем и конвертируем файл
        result = await validate_and_convert(
            temp_file_path,
            file.filename,
            file_id
        )
        
        # Удаляем временный файл
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])

        response_body: dict[str, Any] = {
            "status": "success",
            "is_csv": result["is_csv"],
            "converted": result["converted"],
            "file_path": result["file_path"],
            "original_name": original_filename or file.filename,
            "csv_filename": result["csv_filename"],
        }

        # 1) Сохраняем ОБЫЧНУЮ (raw) CSV в S3
        raw_s3 = None
        norm_s3 = None
        features_norm: list[float] | None = None
        if s3_storage is not None:
            raw_key = f"eeg/{file_id}/raw.csv"
            with open(result["file_path"], "rb") as f:
                raw_s3 = s3_storage.put_bytes(
                    key=raw_key,
                    data=f.read(),
                    content_type="text/csv",
                )

            # 2) «Нормализованная» версия для одного файла:
            #    считаем 611 признаков, вычитаем population_mean (если есть), сохраняем JSON в S3.
            try:
                data_mat = pd.read_csv(result["file_path"], header=None, dtype=np.float32).values
                feats = extract_all_features(data_mat)
                if POPULATION_MEAN is not None and int(POPULATION_MEAN.shape[0]) == int(feats.shape[0]):
                    feats = feats - POPULATION_MEAN
                features_norm = feats.astype(np.float32).tolist()
                norm_key = f"eeg/{file_id}/normalized.json"
                norm_s3 = s3_storage.put_json(
                    key=norm_key,
                    obj={
                        "file_id": file_id,
                        "n_features": int(len(features_norm)),
                        "features_wsn": features_norm,
                    },
                )
            except Exception:
                logger.exception("Не удалось подготовить нормализованную версию (features) для S3")

        base_url = os.getenv("KONVERTOR_PUBLIC_URL", "http://localhost:8001").rstrip("/")
        download_url = f"{base_url}/download/{file_id}"
        rabbit_payload = {
            "event": "csv.converted",
            "file_id": file_id,
            "csv_filename": result["csv_filename"],
            "local_path": result["file_path"],
            "original_name": original_filename or file.filename,
            "converted": result["converted"],
            "is_csv": result["is_csv"],
            "download_url": download_url,
            "s3_raw_url": getattr(raw_s3, "http_url", None),
            "s3_normalized_url": getattr(norm_s3, "http_url", None),
        }
        try:
            await publish_converted_file_event(rabbit_payload)
        except Exception:
            logger.exception(
                "Не удалось отправить событие в RabbitMQ (конвертация уже выполнена)"
            )

        return JSONResponse(content=response_body)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("convert_to_csv failed")
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.post("/convert-pair-to-csv")
async def convert_pair_to_csv(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    original_filename_a: Optional[str] = Form(None),
    original_filename_b: Optional[str] = Form(None),
    role_a: str = Form("raw"),
    role_b: str = Form("baseline"),
    pair_id: Optional[str] = Form(None),
):
    """
    Конвертация двух файлов одной «пары» (например, baseline + новый файл)
    с публикацией ОДНОГО сообщения в RabbitMQ, содержащего оба результата.
    """
    pid = pair_id or str(uuid.uuid4())
    try:
        out: list[dict[str, Any]] = []
        for role, up, orig in [
            (role_a, file_a, original_filename_a),
            (role_b, file_b, original_filename_b),
        ]:
            file_id = str(uuid.uuid4())
            temp_file_path = os.path.join(TEMP_DIR, f"{file_id}_{up.filename}")
            async with aiofiles.open(temp_file_path, "wb") as out_file:
                content = await up.read()
                await out_file.write(content)

            result = await validate_and_convert(temp_file_path, up.filename, file_id)

            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

            if result.get("error"):
                raise HTTPException(status_code=400, detail=result["error"])

            base_url = os.getenv("KONVERTOR_PUBLIC_URL", "http://localhost:8001").rstrip("/")
            download_url = f"{base_url}/download/{file_id}"
            out.append(
                {
                    "role": role,
                    "file_id": file_id,
                    "csv_filename": result["csv_filename"],
                    "local_path": result["file_path"],
                    "original_name": orig or up.filename,
                    "converted": result["converted"],
                    "is_csv": result["is_csv"],
                    "download_url": download_url,
                }
            )

        # WSN-нормализация должна происходить на стороне konvertor:
        # считаем признаки для обеих CSV и добавляем в payload нормализованные векторы (611).
        try:
            data_a = pd.read_csv(out[0]["local_path"], header=None, dtype=np.float32).values
            data_b = pd.read_csv(out[1]["local_path"], header=None, dtype=np.float32).values
            feat_a = extract_all_features(data_a)
            feat_b = extract_all_features(data_b)
            feat_a_wsn, feat_b_wsn = within_subject_normalize_pair(feat_a, feat_b)
            out[0]["features_wsn"] = feat_a_wsn.tolist()
            out[1]["features_wsn"] = feat_b_wsn.tolist()
            out[0]["n_features"] = int(feat_a_wsn.shape[0])
            out[1]["n_features"] = int(feat_b_wsn.shape[0])
        except Exception:
            logger.exception("Не удалось посчитать WSN-признаки для пары (будет только CSV)")

        rabbit_payload = {
            "event": "csv.pair.converted",
            "pair_id": pid,
            "files": out,
        }
        try:
            await publish_converted_file_event(rabbit_payload)
        except Exception:
            logger.exception("Не удалось отправить pair-событие в RabbitMQ")

        return JSONResponse(content={"status": "success", "pair_id": pid, "files": out})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing pair: {str(e)}")

@app.get("/download/{file_id}")
async def download_file(file_id: str):
    """Скачать конвертированный файл"""
    csv_path = os.path.join(TEMP_DIR, f"{file_id}.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"{file_id}.csv"
    )