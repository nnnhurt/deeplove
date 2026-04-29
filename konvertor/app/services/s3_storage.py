from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import boto3


@dataclass(frozen=True)
class S3ObjectRef:
    bucket: str
    key: str
    http_url: str


class S3Storage:
    def __init__(self) -> None:
        self.bucket = (os.getenv("AWS_STORAGE_BUCKET_NAME") or "").strip()
        if not self.bucket:
            raise RuntimeError("AWS_STORAGE_BUCKET_NAME is required for S3 upload")

        self.endpoint_url = (os.getenv("AWS_S3_ENDPOINT_URL") or "").strip()
        if not self.endpoint_url:
            raise RuntimeError("AWS_S3_ENDPOINT_URL is required for S3 upload")

        self.access_key = os.getenv("AWS_ACCESS_KEY_ID") or ""
        self.secret_key = os.getenv("AWS_SECRET_ACCESS_KEY") or ""

        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
        )

    def put_bytes(self, *, key: str, data: bytes, content_type: str) -> S3ObjectRef:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )
        # SeaweedFS S3 gateway обычно отдаёт объекты по /<bucket>/<key>
        base = self.endpoint_url.rstrip("/")
        http_url = f"{base}/{self.bucket}/{key}"
        return S3ObjectRef(bucket=self.bucket, key=key, http_url=http_url)

    def put_json(self, *, key: str, obj: dict[str, Any]) -> S3ObjectRef:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return self.put_bytes(key=key, data=data, content_type="application/json")

