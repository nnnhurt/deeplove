import os
import magic
from typing import Dict, Any

class FileService:
    """Сервис для работы с файлами"""
    
    def __init__(self, temp_dir: str):
        self.temp_dir = temp_dir
    
    def validate_file_type(self, file_path: str) -> Dict[str, Any]:
        """Валидация типа файла"""
        try:
            mime = magic.from_file(file_path, mime=True)
            return {
                "valid": True,
                "mime_type": mime,
                "is_csv": mime == "text/csv" or file_path.endswith('.csv')
            }
        except Exception as e:
            return {
                "valid": False,
                "error": str(e)
            }
    
    def get_file_extension(self, filename: str) -> str:
        """Получить расширение файла"""
        return os.path.splitext(filename)[1].lower()