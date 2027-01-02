"""Тесты загрузки данных."""

from pathlib import Path
import pandas as pd
import pytest

from avo_deep2 import config
from avo_deep2.data import (
    _assert_kaggle_release,
    _csv_record_count,
    _find_kaggle_csv,
    _sha256_file,
    load_data,
    resolve_data,
)


def test_load_data_schema_and_hash(tmp_path, monkeypatch):
    path = tmp_path / "films_data.csv"
    frame = pd.DataFrame(
        {
            "title": ["a"],
            "type": ["film"],
            "genre": ["драма"],
            "imdb_rating": [7.5],
            "summary": ["s"],
            "plot": ["текст сюжета"],
        }
    )
    frame.to_csv(path, index=False)
    monkeypatch.setattr(config, "DATA_SHA256", None)
    df = load_data(path)
    assert len(df) == 1
    assert "avo_meta" in df.attrs


def test_csv_record_count_ignores_newlines_inside_quotes(tmp_path, monkeypatch):
    path = tmp_path / "films_data.csv"
    path.write_text(
        "title,type,genre,imdb_rating,summary,plot\n"
        '"a","film","драма",7.0,"s","первая строка\nвторая строка"\n',
        encoding="utf-8",
    )
    physical = sum(1 for _ in path.open(encoding="utf-8")) - 1
    assert physical > 1
    assert _csv_record_count(path) == 1
    digest = _sha256_file(path)
    monkeypatch.setattr(config, "KAGGLE_SHA256_PREFIX", digest)
    monkeypatch.setattr(config, "KAGGLE_ROW_COUNT", 1)
    _assert_kaggle_release(path)


def test_resolve_data_without_kaggle_input_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "KAGGLE_INPUT_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="/kaggle/input"):
        resolve_data()


def test_find_kaggle_csv_deduplicates_by_realpath(tmp_path, monkeypatch):
    root = tmp_path / "input"
    ds = root / "datasets" / "movie-plots-from-wikipedia-in-russian"
    ds.mkdir(parents=True)
    csv_path = ds / config.DATA_FILE
    csv_path.write_text(
        "title,type,genre,imdb_rating,summary,plot\n"
        '"a","film","драма",7.0,"s","сюжет"\n',
        encoding="utf-8",
    )
    link = root / "other" / config.DATA_FILE
    link.parent.mkdir(parents=True)
    link.symlink_to(csv_path)
    monkeypatch.setattr(config, "KAGGLE_INPUT_DIR", str(root))
    digest = _sha256_file(csv_path)
    monkeypatch.setattr(config, "KAGGLE_SHA256_PREFIX", digest)
    monkeypatch.setattr(config, "KAGGLE_ROW_COUNT", 1)
    found = _find_kaggle_csv()
    assert found == csv_path