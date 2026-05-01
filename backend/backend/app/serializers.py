from rest_framework import serializers
from .models import Person
from .models import FileRecord

class PersonSerializer(serializers.ModelSerializer): 
    class Meta: 
        model = Person
        fields = '__all__'


class FileRecordSerializer(serializers.ModelSerializer):
    """
    Сериализатор для модели FileRecord
    """
    file_url = serializers.SerializerMethodField(read_only=True)
    file_size_display = serializers.SerializerMethodField(read_only=True)
    status_display = serializers.SerializerMethodField(read_only=True)
    
    class Meta:
        model = FileRecord
        fields = [
            'id', 'file', 'filename', 'file_size', 'file_size_display',
            'content_type', 'status', 'description', 'created_at',
            'updated_at', 'file_url', 'file_extension',
            'error_message', 'result_pred', 'result_proba', 'status_display',
            's3_raw_url', 's3_normalized_url', 'result_timeline'
        ]
        read_only_fields = [
            'id', 'filename', 'file_size', 'content_type',
            'created_at', 'updated_at', 'status'
        ]
    
    def get_file_url(self, obj):
        """Возвращает URL файла"""
        request = self.context.get('request')
        if obj.file and request:
            return request.build_absolute_uri(obj.file.url)
        return obj.file_url
    
    def get_file_size_display(self, obj):
        """Возвращает размер файла в человеко-читаемом формате"""
        if not obj.file_size:
            return "0 B"
        num = float(obj.file_size)
        for unit in ["B", "KB", "MB", "GB"]:
            if num < 1024.0:
                return f"{num:.2f} {unit}"
            num /= 1024.0
        return f"{num:.2f} TB"

    def get_status_display(self, obj):
        return obj.get_status_display()


class FileUploadSerializer(serializers.ModelSerializer):
    """
    Сериализатор для загрузки файлов
    """
    class Meta:
        model = FileRecord
        fields = ['file', 'description']
    
    def create(self, validated_data):
        """Создание записи с файлом"""
        request = self.context.get("request")
        if request and request.user.is_authenticated:
            validated_data["user"] = request.user
        file_obj = validated_data["file"]
        validated_data["filename"] = file_obj.name
        validated_data["file_size"] = file_obj.size
        validated_data["content_type"] = file_obj.content_type

        return super().create(validated_data)