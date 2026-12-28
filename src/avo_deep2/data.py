"""Загрузка и проверка датасета фильмов."""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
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


def get_kaggle_token() -> str | None:
    """Прочитать токен Kaggle из окружения или секретов.

    Возвращает токен или None, если токен не задан.
    """
    name = config.KAGGLE_TOKEN_NAME
    token = os.environ.get(name, "").strip()
    if token:
        return token
    return None


def _find_kaggle_csv() -> Path | None:
    """Найти films_data.csv в подключённых датасетах Kaggle."""
    root = Path(config.KAGGLE_INPUT_DIR)
    if not root.is_dir():
        return None
    by_real: dict[str, Path] = {}
    for path in root.rglob(config.DATA_FILE):
        if path.is_file():
            by_real[os.path.realpath(path)] = path
    matches = list(by_real.values())
    if not matches:
        return None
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


def _download_kaggle_dataset(dest_dir: Path) -> Path:
    """Скачать датасет через Kaggle API во временную папку."""
    token = get_kaggle_token()
    if not token:
        raise RuntimeError(
            "Нет файла данных и не задан секрет "
            f"{config.KAGGLE_TOKEN_NAME}. Подключите датасет Kaggle "
            "или задайте токен в окружении."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env[config.KAGGLE_TOKEN_NAME] = token
    slug = f"{config.DATASET_REF}/{config.DATASET_VERSION}"
    cmd = [
        "kaggle",
        "datasets",
        "download",
        slug,
        "-p",
        str(dest_dir),
        "--unzip",
    ]
    last_err = ""
    for attempt in range(3):
        try:
            subprocess.run(
                cmd,
                check=True,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            target = dest_dir / config.DATA_FILE
            if target.is_file():
                _assert_kaggle_release(target)
                return target
            nested = list(dest_dir.rglob(config.DATA_FILE))
            if nested:
                _assert_kaggle_release(nested[0])
                return nested[0]
            raise FileNotFoundError(
                f"После скачивания нет файла {config.DATA_FILE}"
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_err = str(exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(
        "Не удалось скачать датасет через Kaggle API "
        f"после трёх попыток: {last_err}"
    )


def _download_hf_mirror(dest_dir: Path) -> Path:
    """Скачать зеркало датасета с Hugging Face (только разработка)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Для зеркала Hugging Face нужен пакет huggingface_hub"
        ) from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    shard_names = (
        "train-00000-of-00001.parquet",
        "validation-00000-of-00001.parquet",
        "test-00000-of-00001.parquet",
    )
    parts = []
    for name in shard_names:
        path = hf_hub_download(
            repo_id="B1KO1L/movie-plots-from-wikipedia-in-russian",
            filename=f"data/{name}",
            repo_type="dataset",
        )
        parts.append(pd.read_parquet(path))
    frame = pd.concat(parts, ignore_index=True)
    target = dest_dir / config.DATA_FILE
    frame.to_csv(target, index=False)
    return target


def resolve_data(local_path: str | None = None) -> Path:
    """Найти файл данных или скачать его запасным способом.

    Сначала ищет файл в /kaggle/input. Локальный путь допускается только
    при разработке. Если файла нет, скачивает датасет через Kaggle API.

    Аргументы:
        local_path: путь к локальной копии для разработки.

    Возвращает путь к CSV-файлу.
    """
    if local_path:
        path = Path(local_path)
        if path.is_file():
            return path.resolve()
    found = _find_kaggle_csv()
    if found is not None:
        _assert_kaggle_release(found)
        return found.resolve()
    cache = Path(tempfile.gettempdir()) / "avo_deep2_data_cache"
    cached = cache / config.DATA_FILE
    if cached.is_file():
        try:
            _assert_kaggle_release(cached)
        except ValueError:
            cached.unlink(missing_ok=True)
        else:
            return cached.resolve()
    return _download_kaggle_dataset(cache).resolve()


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