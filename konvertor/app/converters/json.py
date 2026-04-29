import os
import json
import pandas as pd
from typing import Optional
from .base import BaseConverter

class JSONConverter(BaseConverter):
    """Конвертер JSON файлов"""
    
    def can_convert(self, file_path: str, filename: str) -> bool:
        ext = os.path.splitext(filename)[1].lower()
        return ext == '.json'
    
    async def convert(self, file_path: str, filename: str) -> Optional[str]:
        try:
            # Читаем JSON файл
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Преобразуем в DataFrame
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.DataFrame([data])
            else:
                return None
            
            # Создаем путь для CSV
            csv_path = file_path.replace('.json', '.csv')
            
            # Сохраняем как CSV
            self._save_csv(df, csv_path)
            
            return csv_path
            
        except Exception as e:
            print(f"Error converting JSON: {e}")
            return None