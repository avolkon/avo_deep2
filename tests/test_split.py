"""Тесты разбиения данных."""

import pandas as pd

from avo_deep2.split import check_splits, filter_rows, make_splits


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "title": [f"t{i}" for i in range(20)],
            "type": ["film"] * 20,
            "genre": ["драма"] * 20,
            "imdb_rating": [5.0 + i * 0.1 for i in range(20)],
            "summary": ["s"] * 20,
            "plot": [f"сюжет номер {i}" for i in range(20)],
        }
    )


def test_filter_and_split_no_leakage():
    df = _sample_df()
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    cleaned = filter_rows(df)
    splits = make_splits(cleaned)
    check_splits(splits)
    assert len(splits["train"]) > 0


def test_same_plot_not_in_two_splits():
    df = _sample_df()
    df.loc[5, "plot"] = df.loc[0, "plot"]
    df.loc[5, "title"] = "другой title"
    cleaned = filter_rows(df)
    splits1 = make_splits(cleaned)
    splits2 = make_splits(cleaned)
    assert len(splits1["train"]) == len(splits2["train"])
    check_splits(splits1)