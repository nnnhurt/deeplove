from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional

class BaseConverter(ABC):
    """Базовый класс для конвертеров файлов"""
    
    @abstractmethod
    def can_convert(self, file_path: str, filename: str) -> bool:
        """Проверяет, может ли конвертер обработать файл"""
        pass
    
    @abstractmethod
    async def convert(self, file_path: str, filename: str) -> Optional[str]:
        """Конвертирует файл в CSV и возвращает путь к CSV"""
        pass
    
    def _save_csv(self, df: pd.DataFrame, output_path: str) -> str:
        """Сохраняет DataFrame в CSV"""
        # Для пайплайна классификации ожидается чистая числовая матрица:
        # без заголовков и без индексов.
        df.to_csv(output_path, index=False, header=False, encoding='utf-8')
        return output_path