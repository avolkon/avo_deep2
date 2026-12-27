"""Тесты загрузки данных."""

from pathlib import Path
import pandas as pd
import pytest

from avo_deep2 import config
from avo_deep2.data import get_kaggle_token, load_data, resolve_data


def test_get_kaggle_token_from_env(monkeypatch):
    monkeypatch.setenv(config.KAGGLE_TOKEN_NAME, "secret-token")
    assert get_kaggle_token() == "secret-token"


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


def test_resolve_local_path():
    path = Path("data/films_data.csv")
    if path.is_file():
        resolved = resolve_data(str(path))
        assert resolved.is_file()


def test_download_without_token_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "avo_deep2.data._find_kaggle_csv",
        lambda: None,
    )
    monkeypatch.setattr(
        "avo_deep2.data.get_kaggle_token",
        lambda: None,
    )
    monkeypatch.setattr(
        "avo_deep2.data._download_hf_mirror",
        lambda dest: (_ for _ in ()).throw(
            RuntimeError("no mirror")
        ),
    )
    with pytest.raises(RuntimeError):
        resolve_data(None)