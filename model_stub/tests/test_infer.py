from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_service


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_infer_returns_mock_structure(client: TestClient) -> None:
    body = {
        "event": "csv.converted",
        "file_id": "abc-123",
        "download_url": "http://konvertor:8001/download/abc-123",
        "csv_filename": "abc-123.csv",
    }
    r = client.post("/v1/infer", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["mock"] is True
    assert data["file_id"] == "abc-123"
    assert "model_raw" in data
    assert data["model_raw"]["logits"] == [0.12, 0.88]


def test_infer_with_patched_magic_mock(client: TestClient) -> None:
    """Проверка, что внутренний мок можно подменить (как будущий реальный forward)."""
    svc = get_service()
    fake = MagicMock()
    fake.forward.return_value = {"custom": True}

    with patch.object(svc, "_net", fake):
        r = client.post(
            "/v1/infer",
            json={"file_id": "x", "download_url": "http://example/csv"},
        )
    assert r.status_code == 200
    assert r.json()["model_raw"] == {"custom": True}
