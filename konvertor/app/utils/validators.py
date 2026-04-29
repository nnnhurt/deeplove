import os
import magic
from typing import Dict, Any
from ..converters.factory import ConverterFactory

converter_factory = ConverterFactory()

async def validate_and_convert(
    file_path: str,
    filename: str,
    file_id: str
) -> Dict[str, Any]:
    """
    Валидирует файл и конвертирует его в CSV если необходимо
    
    Args:
        file_path: Путь к файлу
        filename: Имя файла
        file_id: Уникальный идентификатор файла
    
    Returns:
        dict: Результат валидации и конвертации
    """
    
    # Проверяем MIME тип файла
    mime = magic.from_file(file_path, mime=True)
    is_csv = mime == "text/csv" or filename.lower().endswith('.csv')
    
    # Если файл уже CSV, возвращаем его
    if is_csv:
        # Перемещаем файл с новым именем
        csv_path = os.path.join(os.path.dirname(file_path), f"{file_id}.csv")
        os.rename(file_path, csv_path)
        
        return {
            "is_csv": True,
            "converted": False,
            "file_path": csv_path,
            "csv_filename": f"{file_id}.csv"
        }
    
    # Ищем подходящий конвертер
    converter = converter_factory.get_converter(file_path, filename)
    
    if not converter:
        return {
            "error": f"Unsupported file type: {filename}. Supported types: CSV, Excel, JSON"
        }
    
    # Конвертируем файл
    csv_path = await converter.convert(file_path, filename)
    
    if not csv_path:
        return {
            "error": f"Failed to convert {filename} to CSV"
        }
    
    # Переименовываем с file_id
    final_csv_path = os.path.join(os.path.dirname(file_path), f"{file_id}.csv")
    os.rename(csv_path, final_csv_path)
    
    return {
        "is_csv": False,
        "converted": True,
        "file_path": final_csv_path,
        "csv_filename": f"{file_id}.csv",
        "original_format": os.path.splitext(filename)[1]
    }