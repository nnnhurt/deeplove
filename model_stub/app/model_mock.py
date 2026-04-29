"""
Мок-реализация «модели»: вместо нейросети используется MagicMock с фиксированным поведением.
Позже замените MockInferenceService на вызов реального чекпоинта.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock

logger = logging.getLogger(__name__)


class MockInferenceService:
    """
    Обёртка над MagicMock: имитирует вызов forward() / predict() как у Torch/ONNX.
    """

    def __init__(self) -> None:
        self._net = MagicMock(name="MockNeuralNet")
        # «Выход сети» — детерминированный мок-ответ
        self._net.forward.return_value = {
            "logits": [0.12, 0.88],
            "embedding_dim": 8,
        }
        self._net.eval = MagicMock()

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Прогон через мок-сеть и сбор ответа для API."""
        tensor_like = {"batch": 1, "features_from": payload.get("file_id", "unknown")}
        raw_out = self._net.forward(tensor_like)

        return {
            "mock": True,
            "file_id": payload.get("file_id"),
            "download_url": payload.get("download_url"),
            "model_raw": raw_out,
            "note": "Замените MockInferenceService на реальную модель.",
        }
