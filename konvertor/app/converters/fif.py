import os
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any
import gzip
import tempfile
from .base import BaseConverter

try:
    import mne
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False
    print("Warning: MNE-Python not installed. FIF converter will not work.")


class FIFConverter(BaseConverter):
    """
    Конвертер EEG файлов формата FIF (.fif, .fif.gz)
    Поддерживает файлы из Neuromag/Elekta/MEGIN систем,
    а также BrainVision (.vhdr, .vmrb) через MNE
    """
    
    def __init__(self):
        self.supported_extensions = ['.fif', '.fif.gz', '.vhdr', '.vmrb']
        
    def can_convert(self, file_path: str, filename: str) -> bool:
        """Проверяет, может ли конвертер обработать файл"""
        if not MNE_AVAILABLE:
            return False
            
        ext = os.path.splitext(filename)[1].lower()
        
        # Проверка на .fif.gz (двойное расширение)
        if filename.lower().endswith('.fif.gz'):
            return True
            
        return ext in self.supported_extensions
    
    async def convert(self, file_path: str, filename: str) -> Optional[str]:
        """
        Конвертирует FIF/EEG файл в CSV
        
        Args:
            file_path: Путь к исходному файлу
            filename: Имя файла
        
        Returns:
            str: Путь к созданному CSV файлу
        """
        if not MNE_AVAILABLE:
            raise ImportError("MNE-Python is required for FIF conversion. Install with: pip install mne")
        
        try:
            # Определяем тип файла и загружаем данные
            raw_data = self._load_eeg_data(file_path, filename)
            
            if raw_data is None:
                return None
            
            # Извлекаем данные в DataFrame
            df = self._extract_to_dataframe(raw_data, filename)
            
            if df is None or df.empty:
                return None
            
            # Создаем путь для CSV
            csv_path = self._get_csv_path(file_path, filename)
            
            # Сохраняем как CSV
            self._save_csv(df, csv_path)
            
            # Сохраняем метаинформацию отдельным файлом
            self._save_metadata(raw_data, csv_path.replace('.csv', '_metadata.json'))
            
            return csv_path
            
        except Exception as e:
            print(f"Error converting EEG/FIF file: {e}")
            return None
    
    def _load_eeg_data(self, file_path: str, filename: str):
        """Загружает EEG данные с помощью MNE"""
        import mne
        
        ext = os.path.splitext(filename)[1].lower()
        filename_lower = filename.lower()
        
        try:
            # Для BrainVision файлов (.vhdr)
            if ext == '.vhdr' or filename_lower.endswith('.vhdr'):
                # Для BrainVision нужны все три файла в одной директории
                base_path = file_path.replace('.vhdr', '')
                raw = mne.io.read_raw_brainvision(file_path, preload=True)
                
            # Для FIF файлов Neuromag/Elekta/MEGIN
            elif ext == '.fif' or filename_lower.endswith('.fif.gz'):
                # Поддержка сжатых FIF файлов
                if filename_lower.endswith('.fif.gz'):
                    # Создаем временный файл для распаковки
                    with tempfile.NamedTemporaryFile(suffix='.fif', delete=False) as tmp:
                        with gzip.open(file_path, 'rb') as f_in:
                            tmp.write(f_in.read())
                            tmp_path = tmp.name
                    
                    try:
                        raw = mne.io.read_raw_fif(tmp_path, preload=True)
                    finally:
                        # Удаляем временный файл
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                else:
                    raw = mne.io.read_raw_fif(file_path, preload=True)
                    
            # Для других EEG форматов, которые MNE может прочитать
            else:
                # Пробуем определить формат автоматически
                raw = mne.io.read_raw(file_path, preload=True)

            # 1) Оставляем только EEG (убираем MEG/Stim/Misc), чтобы не ломать пайплайн признаков.
            try:
                raw.pick_types(
                    eeg=True,
                    meg=False,
                    stim=False,
                    eog=False,
                    ecg=False,
                    emg=False,
                    misc=False,
                )
            except Exception:
                # Если pick_types недоступен/упал — оставляем как есть, но дальше можем обрезать каналы.
                pass

            # 2) Приводим частоту дискретизации к 500 Hz (под это заточены признаки).
            try:
                sfreq = float(raw.info.get("sfreq") or 0.0)
                if sfreq and abs(sfreq - 500.0) > 1e-3:
                    raw.resample(500.0)
            except Exception:
                pass

            # 3) Гарантируем 19 каналов в фиксированном порядке.
            target_19 = [
                "Fp1", "Fp2",
                "F7", "F3", "Fz", "F4", "F8",
                "T3", "C3", "Cz", "C4", "T4",
                "T5", "P3", "Pz", "P4", "T6",
                "O1", "O2",
            ]
            ch_names = list(raw.ch_names)
            if all(name in ch_names for name in target_19):
                raw.pick_channels(target_19, ordered=False)
            else:
                # fallback: берём первые 19 EEG-каналов, чтобы размер признаков был 611
                if len(ch_names) < 19:
                    print(f"Error loading EEG data with MNE: expected >=19 EEG channels, got {len(ch_names)}")
                    return None
                raw.pick_channels(ch_names[:19], ordered=False)

            return raw
            
        except Exception as e:
            print(f"Error loading EEG data with MNE: {e}")
            return None
    
    def _extract_to_dataframe(self, raw_data, filename: str) -> Optional[pd.DataFrame]:
        """Извлекает EEG данные в DataFrame"""
        try:
            # Получаем данные
            data, times = raw_data[:, :]
            
            # Для downstream классификатора нужна только числовая матрица (T x C),
            # без текстовых названий каналов и без дополнительных колонок (time/timestamp/event).
            df = pd.DataFrame(data.T)
            
            # Добавляем информацию о стимулах/событиях, если есть
            events = self._extract_events(raw_data)
            if events is not None and len(events) > 0:
                # Создаем колонку для событий (по умолчанию 0)
                # События сохраняем только в metadata, чтобы CSV оставался числовой матрицей.
                pass
                
                # Добавляем события в соответствующие временные точки
                # (ничего не делаем)
            
            return df
            
        except Exception as e:
            print(f"Error extracting data to DataFrame: {e}")
            return None
    
    def _extract_events(self, raw_data) -> Optional[Dict[str, Any]]:
        """Извлекает события/стимулы из данных"""
        try:
            import mne
            
            # Пытаемся найти события
            events = None
            if 'STI101' in raw_data.ch_names:
                events = mne.find_events(raw_data, stim_channel='STI101', verbose=False)
            
            if events is None or len(events) == 0:
                # Пробуем другие возможные названия стимульных каналов
                stim_channels = ['STI001', 'STI014', 'STI101', 'STI201', 'STIM']
                for stim_ch in stim_channels:
                    if stim_ch in raw_data.ch_names:
                        events = mne.find_events(
                            raw_data, 
                            stim_channel=stim_ch, 
                            verbose=False
                        )
                        if events is not None and len(events) > 0:
                            break
            
            if events is not None and len(events) > 0:
                return {
                    'time': events[:, 0] / raw_data.info['sfreq'],
                    'id': events[:, 2]
                }
            
            return None
            
        except Exception as e:
            print(f"Error extracting events: {e}")
            return None
    
    def _save_metadata(self, raw_data, metadata_path: str):
        """Сохраняет метаинформацию о записи в JSON файл"""
        import json
        
        metadata = {
            "file_info": {
                "channels_count": len(raw_data.ch_names),
                "channels": raw_data.ch_names,
                "sampling_frequency": raw_data.info['sfreq'],
                "duration_seconds": raw_data.times[-1] if len(raw_data.times) > 0 else 0,
                "n_times": raw_data.n_times
            },
            "measurement_info": {
                "measurement_date": str(raw_data.info['meas_date']) if raw_data.info['meas_date'] else None,
                "description": raw_data.info.get('description', ''),
                "subject_info": self._parse_subject_info(raw_data.info.get('subject_info', {}))
            },
            "channel_types": {
                ch: str(ch_type) 
                for ch, ch_type in zip(raw_data.ch_names, raw_data.get_channel_types())
            }
        }
        
        # Добавляем информацию о фильтрах
        if 'highpass' in raw_data.info:
            metadata['measurement_info']['highpass'] = raw_data.info['highpass']
        if 'lowpass' in raw_data.info:
            metadata['measurement_info']['lowpass'] = raw_data.info['lowpass']
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
    
    def _parse_subject_info(self, subject_info: dict) -> dict:
        """Парсит информацию о субъекте"""
        if not subject_info:
            return {}
        
        return {
            'id': subject_info.get('id'),
            'name': subject_info.get('name'),
            'sex': subject_info.get('sex'),
            'birthday': str(subject_info.get('birthday')) if subject_info.get('birthday') else None
        }
    
    def _get_csv_path(self, file_path: str, filename: str) -> str:
        """Генерирует путь для CSV файла"""
        # Определяем базовое имя без расширений
        base_name = filename
        
        # Убираем .fif.gz
        if base_name.lower().endswith('.fif.gz'):
            base_name = base_name[:-7]
        else:
            # Убираем последнее расширение
            base_name = os.path.splitext(base_name)[0]
        
        # Убираем .vhdr или .vmrb
        if base_name.lower().endswith('.vhdr'):
            base_name = base_name[:-5]
        elif base_name.lower().endswith('.vmrb'):
            base_name = base_name[:-5]
        
        # Создаем полный путь для CSV
        csv_path = os.path.join(
            os.path.dirname(file_path),
            f"{base_name}_eeg_data.csv"
        )
        
        return csv_path