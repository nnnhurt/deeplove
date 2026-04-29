import logging

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.http import HttpResponse, JsonResponse
from rest_framework import generics, status, viewsets
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from .models import FileRecord, Person
from .serializers import (
    FileRecordSerializer,
    FileUploadSerializer,
    PersonSerializer,
)
from .eeg_formats import is_eeg_filename
from .services.converter_client import ConverterClient

logger = logging.getLogger(__name__)


def health_check(request):
    return JsonResponse({"status": "ok"})


class PersonViewSet(viewsets.ModelViewSet):
    queryset = Person.objects.all()
    serializer_class = PersonSerializer
    permission_classes = []


def process_eeg_file(request):
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return JsonResponse({"error": "No file provided"}, status=400)

    filename = uploaded_file.name
    if not is_eeg_filename(filename):
        return JsonResponse(
            {"error": "Unsupported file type for EEG conversion"},
            status=400,
        )

    saved_name = default_storage.save(
        f"eeg/{filename}", ContentFile(uploaded_file.read())
    )
    converter = ConverterClient()
    try:
        with default_storage.open(saved_name, "rb") as stored:
            wrapped = ContentFile(stored.read(), name=filename)
            result = converter.convert_with_local_copy(wrapped, filename)

        if result.get("status") == "success":
            return JsonResponse(
                {
                    "success": True,
                    "converted": result.get("converted"),
                    "csv_file": result.get("csv_filename"),
                    "channels_count": result.get("channels_count"),
                    "sampling_rate": result.get("sampling_rate"),
                }
            )
        return JsonResponse({"error": "Conversion failed"}, status=400)
    except Exception as e:
        logger.exception("EEG conversion failed")
        return JsonResponse({"error": str(e)}, status=500)


class FileRecordViewSet(viewsets.ModelViewSet):
    """
    ViewSet для управления файлами
    """

    permission_classes = [IsAuthenticated]
    serializer_class = FileRecordSerializer
    parser_classes = [MultiPartParser, FormParser]

    def get_queryset(self):
        return FileRecord.objects.filter(user=self.request.user).order_by("-created_at")

    def get_serializer_class(self):
        """Выбор сериализатора в зависимости от действия"""
        if self.action == "create":
            return FileUploadSerializer
        return FileRecordSerializer

    def create(self, request, *args, **kwargs):
        """
        Загрузка нового файла
        """
        serializer = self.get_serializer(
            data=request.data, context={"request": request}
        )

        if serializer.is_valid():
            file_record = serializer.save(
                status=FileRecord.Status.PENDING, user=request.user
            )

            try:
                converter_client = ConverterClient()
                converter_client.convert_async(file_record.id)
            except Exception as e:
                logger.error("Ошибка при запуске конвертации: %s", e)

            return Response(
                FileRecordSerializer(file_record, context={"request": request}).data,
                status=status.HTTP_201_CREATED,
            )

        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    @action(detail=True, methods=["get"])
    def download(self, request, pk=None):
        """
        Скачивание файла
        """
        file_record = self.get_object()

        if not file_record.file:
            return Response(
                {"error": "Файл не найден"},
                status=status.HTTP_404_NOT_FOUND,
            )

        response = HttpResponse(
            file_record.file.read(),
            content_type="application/octet-stream",
        )
        response["Content-Disposition"] = (
            f'attachment; filename="{file_record.filename}"'
        )

        return response

    @action(detail=True, methods=["post"])
    def convert(self, request, pk=None):
        """
        Запуск конвертации файла
        """
        file_record = self.get_object()

        file_record.status = FileRecord.Status.PROCESSING
        file_record.save()

        try:
            converter_client = ConverterClient()
            result = converter_client.convert_stored_file(
                file_record.file, file_record.filename
            )

            file_record.status = FileRecord.Status.COMPLETED
            file_record.save()

            return Response(
                {
                    "status": "success",
                    "message": "Конвертация завершена успешно",
                    "result": result,
                }
            )
        except Exception as e:
            logger.error("Ошибка конвертации: %s", e, exc_info=True)
            file_record.status = FileRecord.Status.FAILED
            file_record.save()

            return Response(
                {"error": f"Ошибка конвертации: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class FileUploadView(generics.CreateAPIView):
    """
    Альтернативное представление для загрузки файлов
    """

    permission_classes = [IsAuthenticated]
    serializer_class = FileUploadSerializer
    parser_classes = [MultiPartParser, FormParser]

    def get_queryset(self):
        return FileRecord.objects.filter(user=self.request.user)

    def post(self, request, *args, **kwargs):
        serializer = self.get_serializer(
            data=request.data, context={"request": request}
        )

        if serializer.is_valid():
            file_record = serializer.save(
                status=FileRecord.Status.PENDING, user=request.user
            )

            try:
                converter_client = ConverterClient()
                converter_client.convert_async(file_record.id)
            except Exception as e:
                logger.error("Ошибка при запуске конвертации: %s", e)

            return Response(
                FileRecordSerializer(file_record, context={"request": request}).data,
                status=status.HTTP_201_CREATED,
            )

        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
