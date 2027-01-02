"""Загрузка и проверка датасета фильмов."""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

import pandas as pd

from avo_deep2 import config


def _sha256_file(path: Path) -> str:
    """Вычислить SHA-256 содержимого файла."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_kaggle_csv() -> Path:
    """Найти films_data.csv в подключённых датасетах Kaggle."""
    root = Path(config.KAGGLE_INPUT_DIR)
    if not root.is_dir():
        raise FileNotFoundError(
            "Каталог /kaggle/input не найден. Запустите на Kaggle "
            "и подключите датасет "
            "maksimpotorochin/movie-plots-from-wikipedia-in-russian."
        )
    by_real: dict[str, Path] = {}
    for path in root.rglob(config.DATA_FILE):
        if path.is_file():
            by_real[os.path.realpath(path)] = path
    matches = list(by_real.values())
    if not matches:
        raise FileNotFoundError(
            f"В {config.KAGGLE_INPUT_DIR} нет файла {config.DATA_FILE}. "
            "Подключите датасет "
            "maksimpotorochin/movie-plots-from-wikipedia-in-russian."
        )
    if len(matches) == 1:
        return matches[0]
    preferred = [
        p for p in matches
        if "movie-plots-from-wikipedia-in-russian" in str(p)
    ]
    if len(preferred) == 1:
        return preferred[0]
    paths = "\n".join(str(p) for p in matches)
    raise FileNotFoundError(
        "Найдено несколько файлов films_data.csv; уточните датасет:\n"
        f"{paths}"
    )


def _csv_record_count(path: Path) -> int:
    """Число записей в CSV (поля с переносами в кавычках — одна строка)."""
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        return sum(1 for _ in csv.reader(handle)) - 1


def _assert_kaggle_release(path: Path) -> None:
    """Проверить релиз Kaggle по SHA-256 и числу строк."""
    digest = _sha256_file(path)
    if not digest.startswith(config.KAGGLE_SHA256_PREFIX):
        raise ValueError(
            "SHA-256 не совпадает с релизом Kaggle: "
            f"ожидали префикс {config.KAGGLE_SHA256_PREFIX[:16]}…, "
            f"получено {digest[:16]}…"
        )
    rows = _csv_record_count(path)
    if abs(rows - config.KAGGLE_ROW_COUNT) > 5:
        raise ValueError(
            f"Ожидали ~{config.KAGGLE_ROW_COUNT} строк, в файле {rows}"
        )


def resolve_data() -> Path:
    """Вернуть путь к films_data.csv из подключённого датасета Kaggle."""
    path = _find_kaggle_csv()
    _assert_kaggle_release(path)
    return path.resolve()


def load_data(path: Path) -> pd.DataFrame:
    """Прочитать CSV и проверить схему и контрольную сумму.

    Аргументы:
        path: путь к CSV-файлу.

    Возвращает исходную таблицу.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл данных не найден: {path}")
    digest = _sha256_file(path)
    if config.DATA_SHA256 and digest != config.DATA_SHA256:
        raise ValueError(
            "SHA-256 файла не совпадает с ожидаемым: "
            f"ожидалось {config.DATA_SHA256}, получено {digest}"
        )
    df = pd.read_csv(path)
    missing = [c for c in config.COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"В данных отсутствуют столбцы: {missing}")
    meta = {
        "path": str(path),
        "rows": len(df),
        "sha256": digest,
        "columns": list(df.columns),
    }
    df.attrs["avo_meta"] = meta
    return df


def data_provenance(df: pd.DataFrame) -> dict:
    """Вернуть метаданные загрузки из атрибутов таблицы."""
    return dict(df.attrs.get("avo_meta", {}))