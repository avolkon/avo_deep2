"""Загрузка и проверка датасета фильмов."""

from pathlib import Path

import pandas as pd


def get_kaggle_token() -> str | None:
    """Прочитать токен Kaggle из окружения или секретов.

    Возвращает токен или None, если токен не задан.
    """
    raise NotImplementedError


def resolve_data(local_path: str | None = None) -> Path:
    """Найти файл данных или скачать его запасным способом.

    Сначала ищет файл в /kaggle/input. Локальный путь допускается только
    при разработке. Если файла нет, скачивает датасет через Kaggle API.

    Аргументы:
        local_path: путь к локальной копии для разработки.

    Возвращает путь к CSV-файлу.
    """
    raise NotImplementedError


def load_data(path: Path) -> pd.DataFrame:
    """Прочитать CSV и проверить схему и контрольную сумму.

    Аргументы:
        path: путь к CSV-файлу.

    Возвращает исходную таблицу.
    """
    raise NotImplementedError
