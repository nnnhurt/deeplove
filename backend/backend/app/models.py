import os
import uuid

from django.conf import settings
from django.db import models
from django.utils import timezone


class Person(models.Model):
    id = models.BigAutoField(primary_key=True)
    name = models.CharField(max_length=100)
    age = models.PositiveIntegerField()
    email = models.EmailField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name
    

def get_file_upload_path(instance, filename):
    """Генерирует путь для сохранения файла"""
    # Получаем расширение файла
    ext = filename.split('.')[-1] if '.' in filename else ''
    # Генерируем уникальное имя файла
    filename = f"{uuid.uuid4().hex}.{ext}" if ext else uuid.uuid4().hex
    # Формируем путь: uploads/год/месяц/день/имя_файла
    return os.path.join(
        'uploads',
        timezone.now().strftime('%Y/%m/%d'),
        filename
    )




class FileRecord(models.Model):
    """
    Модель для хранения файлов
    """
    class Status(models.TextChoices):
        PENDING = "pending", "В ожидании"
        PROCESSING = "processing", "Обработка"
        COMPLETED = "completed", "Завершено"
        FAILED = "failed", "Ошибка"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="file_records",
        verbose_name="Пользователь",
        null=True,
        blank=True,
    )

    # Основные поля
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    file = models.FileField(
        upload_to=get_file_upload_path,
        verbose_name='Файл'
    )
    filename = models.CharField(max_length=255, verbose_name='Исходное имя файла')
    file_size = models.PositiveIntegerField(verbose_name='Размер файла (байты)', editable=False, null=True, blank=True)
    content_type = models.CharField(max_length=100, verbose_name='MIME тип', blank=True)
    
    # Метаданные
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
        verbose_name='Статус'
    )
    pair_group_id = models.UUIDField(
        null=True,
        blank=True,
        verbose_name='Идентификатор пары (два файла для WSN)',
    )
    description = models.TextField(verbose_name='Описание', blank=True)
    error_message = models.TextField(
        verbose_name="Текст ошибки обработки",
        blank=True,
        default="",
    )
    result_pred = models.CharField(
        max_length=64,
        verbose_name="Результат классификации (label)",
        blank=True,
        default="",
    )
    result_proba = models.JSONField(
        null=True,
        blank=True,
        verbose_name="Вероятности классов",
    )
    s3_raw_url = models.TextField(
        verbose_name="S3 URL сырого CSV (raw.csv) от konvertor",
        blank=True,
        default="",
    )
    s3_normalized_url = models.TextField(
        verbose_name="S3 URL нормализованных данных (normalized.json) от konvertor",
        blank=True,
        default="",
    )
    result_timeline = models.JSONField(
        null=True,
        blank=True,
        verbose_name="Timeline вероятностей (sliding window)",
    )
    
    # Временные метки
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='Создан')
    updated_at = models.DateTimeField(auto_now=True, verbose_name='Обновлен')
    
    class Meta:
        verbose_name = 'Файл'
        verbose_name_plural = 'Файлы'
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['status']),
            models.Index(fields=['created_at']),
        ]
    
    def save(self, *args, **kwargs):
        """Переопределяем save для сохранения информации о файле"""
        if self.file and self._state.adding:
            if not self.filename:
                self.filename = self.file.name
            if self.file_size is None:
                self.file_size = self.file.size
            if not self.content_type and hasattr(self.file.file, "content_type"):
                self.content_type = getattr(self.file.file, "content_type", "") or ""

        super().save(*args, **kwargs)
    
    def __str__(self):
        return f"{self.filename} ({self.get_status_display()})"
    
    @property
    def file_url(self):
        """Возвращает URL файла"""
        if self.file:
            return self.file.url
        return None
    
    @property
    def file_extension(self):
        """Возвращает расширение файла"""
        return os.path.splitext(self.filename)[1].lower() if self.filename else ''
    
    def delete(self, *args, **kwargs):
        """При удалении записи удаляем и сам файл"""
        if self.file:
            self.file.delete(save=False)
        super().delete(*args, **kwargs)