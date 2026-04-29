from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_EXCHANGE_NAME = os.getenv("RABBITMQ_EXCHANGE", "eeg.events")
_ROUTING_KEY = os.getenv("RABBITMQ_ROUTING_KEY", "file.csv.ready")


async def publish_converted_file_event(payload: dict[str, Any]) -> None:
    """
    Публикует JSON о готовом CSV в RabbitMQ (topic exchange).
    Если RABBITMQ_URL не задан или RABBITMQ_DISABLED=1 — ничего не делает.
    """
    if os.getenv("RABBITMQ_DISABLED", "").lower() in ("1", "true", "yes"):
        logger.info("RabbitMQ отключён (RABBITMQ_DISABLED), событие не отправлено")
        return

    url = os.getenv("RABBITMQ_URL", "").strip()
    if not url:
        logger.warning("RABBITMQ_URL не задан — событие не отправлено в RabbitMQ")
        return

    try:
        import aio_pika
    except ImportError:
        logger.exception("aio-pika не установлен")
        return

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    connection = await aio_pika.connect_robust(url)
    try:
        channel = await connection.channel()
        exchange = await channel.declare_exchange(
            _EXCHANGE_NAME,
            aio_pika.ExchangeType.TOPIC,
            durable=True,
        )
        await exchange.publish(
            aio_pika.Message(
                body=body,
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            ),
            routing_key=_ROUTING_KEY,
        )
        logger.info(
            "Событие отправлено в RabbitMQ exchange=%s key=%s",
            _EXCHANGE_NAME,
            _ROUTING_KEY,
        )
    finally:
        await connection.close()
