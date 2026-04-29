from __future__ import annotations

import json
import logging
import signal
import sys
from typing import Any

import pika
import httpx
from django.conf import settings

from app.services.converted_file_stub import handle_converted_file_payload

logger = logging.getLogger(__name__)


def _callback(
    ch: pika.channel.Channel,
    method: Any,
    _properties: Any,
    body: bytes,
) -> None:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        logger.exception("Некорректный JSON в сообщении RabbitMQ")
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        return

    try:
        handle_converted_file_payload(payload)
    except httpx.HTTPStatusError as e:
        status = e.response.status_code if e.response is not None else None
        # 4xx — постоянная ошибка (плохой payload/пропавший файл) → не ретраим бесконечно.
        requeue = not (status is not None and 400 <= int(status) < 500)
        logger.exception(
            "HTTP ошибка при вызове классификатора status=%s requeue=%s",
            status,
            requeue,
        )
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=requeue)
        return
    except Exception:
        logger.exception("Ошибка обработчика заглушки модели")
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
        return

    ch.basic_ack(delivery_tag=method.delivery_tag)


def run_consumer_forever() -> None:
    url = getattr(settings, "RABBITMQ_URL", "") or ""
    if not url.strip():
        logger.error("RABBITMQ_URL не задан — consumer не запускается")
        sys.exit(1)

    exchange = settings.RABBITMQ_EXCHANGE
    queue_name = settings.RABBITMQ_QUEUE
    routing_key = settings.RABBITMQ_ROUTING_KEY

    params = pika.URLParameters(url)
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    channel.exchange_declare(exchange=exchange, exchange_type="topic", durable=True)
    channel.queue_declare(queue=queue_name, durable=True)
    channel.queue_bind(
        exchange=exchange,
        queue=queue_name,
        routing_key=routing_key,
    )
    channel.basic_qos(prefetch_count=1)
    channel.basic_consume(queue=queue_name, on_message_callback=_callback)

    def _stop(_sig: int, _frame: Any) -> None:
        logger.info("Остановка consumer...")
        if connection.is_open:
            connection.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    logger.info(
        "RabbitMQ consumer слушает queue=%s exchange=%s key=%s",
        queue_name,
        exchange,
        routing_key,
    )
    channel.start_consuming()
