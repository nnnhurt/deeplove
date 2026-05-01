from __future__ import annotations

import logging
from typing import Any

import boto3
import httpx
from django.conf import settings

logger = logging.getLogger(__name__)


def handle_converted_file_payload(payload: dict[str, Any]) -> None:
    """
    Проксирует событие из RabbitMQ в отдельный сервис model_stub (классификатор по HTTP).

    Ожидаемые поля в payload: file_id, download_url, csv_filename, …
    """
    base = (getattr(settings, "MODEL_STUB_URL", None) or "").strip()
    if not base:
        logger.warning("MODEL_STUB_URL пуст — вызов model_stub пропущен")
        return

    url = f"{base.rstrip('/')}/v1/infer"
    logger.info(
        "Вызов model_stub POST %s event=%s file_id=%s pair_id=%s",
        url,
        payload.get("event"),
        payload.get("file_id"),
        payload.get("pair_id"),
    )

    # Если konvertor сохранил "нормализованную" версию в S3, consumer должен скачать её
    # и передать в model_stub уже в виде features_wsn (611 float).
    s3_norm_url = (payload.get("s3_normalized_url") or "").strip()
    if s3_norm_url and "features_wsn" not in payload:
        from urllib.parse import urlparse

        parsed = urlparse(s3_norm_url)
        # SeaweedFS S3 gateway отдаёт объекты по path-стилю: /<bucket>/<key...>
        path = parsed.path.lstrip("/")
        bucket, _, key = path.partition("/")
        if not bucket or not key:
            raise ValueError(f"Невалидный s3_normalized_url: {s3_norm_url}")

        endpoint_url = (getattr(settings, "AWS_S3_ENDPOINT_URL", None) or "").strip()
        if endpoint_url:
            p2 = urlparse(endpoint_url)
            host = p2.hostname or ""
            # botocore отвергает hostname с '_' (например, seaweedfs_s3)
            if (not p2.scheme) or (not p2.netloc) or ("_" in host):
                endpoint_url = ""
        if not endpoint_url:
            endpoint_url = f"{parsed.scheme}://{parsed.netloc}"

        access = (getattr(settings, "AWS_ACCESS_KEY_ID", None) or "").strip()
        secret = (getattr(settings, "AWS_SECRET_ACCESS_KEY", None) or "").strip()
        if not access or not secret:
            raise ValueError("AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY не настроены для доступа к S3")

        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access,
            aws_secret_access_key=secret,
        )
        obj = s3.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        import json

        norm = json.loads(data.decode("utf-8"))
        feats = norm.get("features_wsn")
        if not isinstance(feats, list) or not feats:
            raise ValueError("normalized.json missing features_wsn")
        payload["features_wsn"] = feats
        payload["n_features"] = int(norm.get("n_features") or len(feats))

    timeout = httpx.Timeout(120.0, connect=10.0)
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            logger.error(
                "model_stub error status=%s body=%s",
                response.status_code,
                response.text[:2000],
            )
            raise
        data = response.json()

    logger.info(
        "model_stub ответ: mock=%s file_id=%s",
        data.get("mock"),
        data.get("file_id"),
    )
    mr = data.get("model_raw") if isinstance(data, dict) else None
    if isinstance(mr, dict):
        # Логируем только компактное резюме, без больших полей.
        logger.info(
            "model_stub результат: pred=%s proba=%s results=%s",
            mr.get("pred"),
            mr.get("proba"),
            mr.get("results"),
        )

        # Дублируем результат на UI: записываем в FileRecord по его id (payload.file_id).
        try:
            from uuid import UUID

            from app.models import FileRecord

            file_id = payload.get("file_id")
            if file_id:
                try:
                    rec = FileRecord.objects.get(pk=UUID(str(file_id)))
                except FileRecord.DoesNotExist:
                    # Если event не относится к UI-записи, просто пропускаем без шума.
                    logger.info("FileRecord не найден для file_id=%s — результат не сохранён", file_id)
                else:
                    rec.result_pred = str(mr.get("pred") or "")
                    proba = mr.get("proba")
                    rec.result_proba = proba if isinstance(proba, (list, dict)) else None
                    # сохраняем ссылки на артефакты konvertor → пригодится фронту/таймлайну
                    rec.s3_raw_url = str(payload.get("s3_raw_url") or "")
                    rec.s3_normalized_url = str(payload.get("s3_normalized_url") or "")
                    rec.save(
                        update_fields=[
                            "result_pred",
                            "result_proba",
                            "s3_raw_url",
                            "s3_normalized_url",
                            "updated_at",
                        ]
                    )
        except Exception:
            logger.exception("Не удалось сохранить результат классификации в FileRecord")
