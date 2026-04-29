from __future__ import annotations

import logging
import os
import tempfile
import threading
from typing import Any
from uuid import UUID

import httpx
from django.conf import settings
from django.core.files.base import File
from django.db import close_old_connections
from django.db.models.fields.files import FieldFile

logger = logging.getLogger(__name__)


class ConverterClient:
    """Клиент для взаимодействия с сервисом конвертера"""

    def __init__(self) -> None:
        self.base_url: str = getattr(
            settings, "CONVERTER_SERVICE_URL", "http://konvertor:8001"
        )
        self.timeout = httpx.Timeout(30.0)
        # Пара файлов + признаки WSN в konvertor могут занимать дольше одного файла
        self.pair_timeout = httpx.Timeout(180.0, connect=30.0)

    async def convert_file(self, file_path: str, filename: str) -> dict[str, Any]:
        """
        Отправляет файл на конвертацию
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            with open(file_path, "rb") as f:
                files = {"file": (filename, f, "application/octet-stream")}
                data = {"original_filename": filename}

                response = await client.post(
                    f"{self.base_url}/convert-to-csv",
                    files=files,
                    data=data,
                )

                if response.status_code == 200:
                    return response.json()
                raise RuntimeError(f"Converter service error: {response.text}")

    async def convert_pair(
        self,
        file_path_a: str,
        filename_a: str,
        file_path_b: str,
        filename_b: str,
        *,
        role_a: str = "raw",
        role_b: str = "baseline",
        pair_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Отправляет ДВА файла на конвертацию одним запросом (konvertor /convert-pair-to-csv),
        чтобы в RabbitMQ ушло ОДНО сообщение с обоими файлами в рамках одного JSON.
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            with open(file_path_a, "rb") as fa, open(file_path_b, "rb") as fb:
                files = {
                    "file_a": (filename_a, fa, "application/octet-stream"),
                    "file_b": (filename_b, fb, "application/octet-stream"),
                }
                data = {
                    "original_filename_a": filename_a,
                    "original_filename_b": filename_b,
                    "role_a": role_a,
                    "role_b": role_b,
                }
                if pair_id:
                    data["pair_id"] = pair_id

                response = await client.post(
                    f"{self.base_url}/convert-pair-to-csv",
                    files=files,
                    data=data,
                )
                if response.status_code == 200:
                    return response.json()
                raise RuntimeError(f"Converter service error: {response.text}")

    def _post_convert_sync(
        self,
        file_path: str,
        filename: str,
        *,
        source_record_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            with open(file_path, "rb") as f:
                files = {"file": (filename, f, "application/octet-stream")}
                data: dict[str, Any] = {"original_filename": filename}
                if source_record_id is not None:
                    data["source_record_id"] = str(source_record_id)
                response = client.post(
                    f"{self.base_url}/convert-to-csv",
                    files=files,
                    data=data,
                )
            if response.status_code == 200:
                return response.json()
            raise RuntimeError(
                f"Converter service error status={response.status_code} body={response.text}"
            )

    def convert_file_sync(
        self,
        file_path: str,
        filename: str,
        *,
        source_record_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        """Синхронная конвертация по пути к локальному файлу."""
        return self._post_convert_sync(file_path, filename, source_record_id=source_record_id)

    def convert_with_local_copy(
        self,
        django_file: File,
        filename: str,
        *,
        source_record_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        """
        Копирует FileField во временный файл и вызывает конвертер (S3 и др.).
        """
        suffix = os.path.splitext(filename)[1] or ""
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                for chunk in django_file.chunks():
                    tmp.write(chunk)
            return self._post_convert_sync(tmp_path, filename, source_record_id=source_record_id)
        finally:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def convert_stored_file(
        self,
        field_file: FieldFile,
        filename: str,
        *,
        source_record_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        """Локальный path, если есть, иначе временная копия (remote storage)."""
        try:
            local_path = field_file.path
        except NotImplementedError:
            local_path = None
        if local_path and os.path.isfile(local_path):
            return self.convert_file_sync(local_path, filename, source_record_id=source_record_id)
        return self.convert_with_local_copy(field_file, filename, source_record_id=source_record_id)

    def convert_for_record(self, file_record_id: UUID | str) -> dict[str, Any]:
        from app.models import FileRecord

        rec = FileRecord.objects.get(pk=file_record_id)
        return self.convert_stored_file(rec.file, rec.filename, source_record_id=rec.id)

    def convert(
        self,
        file_record_id: UUID | str,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        """Синхронная конвертация записи. Параметр file_path не используется (совместимость)."""
        _ = file_path
        return self.convert_for_record(file_record_id)

    def convert_async(self, file_record_id: UUID | str) -> None:
        """Фоновый запуск конвертации без блокировки ответа (подгружает файл из БД)."""

        def _run() -> None:
            close_old_connections()
            from app.models import FileRecord

            try:
                rec = FileRecord.objects.get(pk=file_record_id)
                rec.status = FileRecord.Status.PROCESSING
                rec.error_message = ""
                rec.save(update_fields=["status", "error_message", "updated_at"])

                self.convert_stored_file(rec.file, rec.filename, source_record_id=rec.id)

                rec.status = FileRecord.Status.COMPLETED
                rec.error_message = ""
                rec.save(update_fields=["status", "error_message", "updated_at"])
            except Exception:
                try:
                    rec = FileRecord.objects.get(pk=file_record_id)
                    rec.status = FileRecord.Status.FAILED
                    # Не раздуваем БД огромными трейсбеками/ответами
                    msg = "Ошибка конвертации"
                    try:
                        import traceback

                        msg = traceback.format_exc(limit=3)
                    except Exception:
                        pass
                    rec.error_message = msg[:4000]
                    rec.save(update_fields=["status", "error_message", "updated_at"])
                except Exception:
                    logger.exception("Не удалось обновить статус FAILED для %s", file_record_id)
                logger.exception(
                    "Ошибка фоновой конвертации для записи %s", file_record_id
                )
            finally:
                close_old_connections()

        threading.Thread(target=_run, daemon=True).start()

    def _dump_field_to_temp(self, field_file: FieldFile, filename: str) -> str:
        suffix = os.path.splitext(filename)[1] or ""
        tmp_path: str | None = None
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            for chunk in field_file.chunks():
                tmp.write(chunk)
        assert tmp_path is not None
        return tmp_path

    def _post_convert_pair_sync(
        self,
        path_a: str,
        filename_a: str,
        path_b: str,
        filename_b: str,
        *,
        pair_id: str,
        role_a: str = "raw",
        role_b: str = "baseline",
    ) -> dict[str, Any]:
        with httpx.Client(timeout=self.pair_timeout) as client:
            with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
                files = {
                    "file_a": (filename_a, fa, "application/octet-stream"),
                    "file_b": (filename_b, fb, "application/octet-stream"),
                }
                data = {
                    "original_filename_a": filename_a,
                    "original_filename_b": filename_b,
                    "role_a": role_a,
                    "role_b": role_b,
                    "pair_id": pair_id,
                }
                response = client.post(
                    f"{self.base_url}/convert-pair-to-csv",
                    files=files,
                    data=data,
                )
            if response.status_code == 200:
                return response.json()
            raise RuntimeError(f"Converter pair error: {response.text}")

    def convert_pair_for_records(
        self,
        record_id_a: UUID | str,
        record_id_b: UUID | str,
        pair_id: str,
        *,
        role_a: str = "raw",
        role_b: str = "baseline",
    ) -> dict[str, Any]:
        """
        Два сохранённых FileRecord → один запрос в konvertor /convert-pair-to-csv
        (одно сообщение RabbitMQ с обоими файлами и features_wsn).
        """
        from app.models import FileRecord

        ra = FileRecord.objects.get(pk=record_id_a)
        rb = FileRecord.objects.get(pk=record_id_b)
        tmp_a: str | None = None
        tmp_b: str | None = None
        try:
            try:
                la = ra.file.path
            except NotImplementedError:
                la = None
            try:
                lb = rb.file.path
            except NotImplementedError:
                lb = None
            if la and os.path.isfile(la) and lb and os.path.isfile(lb):
                return self._post_convert_pair_sync(
                    la, ra.filename, lb, rb.filename, pair_id=pair_id,
                    role_a=role_a, role_b=role_b,
                )
            tmp_a = self._dump_field_to_temp(ra.file, ra.filename)
            tmp_b = self._dump_field_to_temp(rb.file, rb.filename)
            return self._post_convert_pair_sync(
                tmp_a, ra.filename, tmp_b, rb.filename, pair_id=pair_id,
                role_a=role_a, role_b=role_b,
            )
        finally:
            for p in (tmp_a, tmp_b):
                if p and os.path.isfile(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    def convert_pair_async(
        self,
        record_id_a: UUID | str,
        record_id_b: UUID | str,
        pair_id: str,
        *,
        role_a: str = "raw",
        role_b: str = "baseline",
    ) -> None:
        """Фоновый запуск парной конвертации (WSN + одно событие в очереди)."""

        def _run() -> None:
            close_old_connections()
            try:
                self.convert_pair_for_records(
                    record_id_a,
                    record_id_b,
                    pair_id,
                    role_a=role_a,
                    role_b=role_b,
                )
            except Exception:
                logger.exception(
                    "Ошибка фоновой парной конвертации pair_id=%s %s %s",
                    pair_id,
                    record_id_a,
                    record_id_b,
                )
            finally:
                close_old_connections()

        threading.Thread(target=_run, daemon=True).start()
