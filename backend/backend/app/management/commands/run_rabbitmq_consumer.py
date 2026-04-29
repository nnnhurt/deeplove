from __future__ import annotations

import logging

from django.core.management.base import BaseCommand

from app.messaging.rabbitmq_worker import run_consumer_forever

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Читает очередь RabbitMQ с готовыми CSV и вызывает заглушку под будущую модель"

    def handle(self, *args: object, **options: object) -> None:
        logging.basicConfig(level=logging.INFO)
        run_consumer_forever()
