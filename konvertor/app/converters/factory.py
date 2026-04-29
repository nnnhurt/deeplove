from typing import List
from .base import BaseConverter
from .json import JSONConverter
from .fif import FIFConverter  # Добавляем импорт

class ConverterFactory:
    """Фабрика для создания конвертеров"""
    
    def __init__(self):
        self._converters: List[BaseConverter] = [
            JSONConverter(),
            FIFConverter(),  # Добавляем FIF конвертер
        ]
    
    def get_converter(self, file_path: str, filename: str) -> BaseConverter:
        """Возвращает подходящий конвертер для файла"""
        for converter in self._converters:
            if converter.can_convert(file_path, filename):
                return converter
        return None