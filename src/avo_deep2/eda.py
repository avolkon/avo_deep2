"""Разведочный анализ данных."""

from __future__ import annotations

import pandas as pd

from avo_deep2.text import tokenize


def summarize(df: pd.DataFrame) -> dict:
    """Собрать сводку о размерах, типах, пропусках и дубликатах.

    Аргументы:
        df: таблица фильмов.

    Возвращает словарь с таблицами сводки.
    """
    overview = pd.DataFrame(
        {
            "показатель": ["строк", "столбцов"],
            "значение": [len(df), len(df.columns)],
        }
    )
    dtypes = df.dtypes.astype(str).reset_index()
    dtypes.columns = ["столбец", "тип"]
    missing = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "столбец", 0: "пропуски"})
    )
    dup_rows = int(df.duplicated().sum())
    dup_titles = int(df["title"].duplicated().sum())
    dup_plots = int(df["plot"].duplicated().sum())
    dup_table = pd.DataFrame(
        {
            "тип": ["полные дубликаты строк", "повторы title", "повторы plot"],
            "количество": [dup_rows, dup_titles, dup_plots],
        }
    )
    rating = df["imdb_rating"]
    rating_stats = pd.DataFrame(
        {
            "метрика": ["min", "max", "mean", "median", "std"],
            "imdb_rating": [
                rating.min(),
                rating.max(),
                rating.mean(),
                rating.median(),
                rating.std(),
            ],
        }
    )
    lengths = df["plot"].astype(str).map(lambda t: len(tokenize(t)))
    len_stats = pd.DataFrame(
        {
            "квантиль": ["min", "25%", "50%", "75%", "max"],
            "слова": [
                lengths.min(),
                lengths.quantile(0.25),
                lengths.quantile(0.5),
                lengths.quantile(0.75),
                lengths.max(),
            ],
        }
    )
    return {
        "overview": overview,
        "dtypes": dtypes,
        "missing": missing,
        "duplicates": dup_table,
        "rating_stats": rating_stats,
        "plot_len_stats": len_stats,
        "type_counts": df["type"].value_counts().reset_index(),
    }


def plot_eda(df: pd.DataFrame, output_dir=None) -> None:
    """Построить распределения рейтинга и длины текстов.

    Аргументы:
        df: таблица фильмов.
        output_dir: каталог для сохранения графиков (опционально).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    lengths = df["plot"].astype(str).map(lambda t: len(tokenize(t)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df["imdb_rating"].hist(bins=30, ax=axes[0])
    axes[0].set_title("Распределение imdb_rating")
    lengths.hist(bins=30, ax=axes[1])
    axes[1].set_title("Длина plot (слова)")
    fig.tight_layout()
    if output_dir is not None:
        from pathlib import Path

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(output_dir) / "eda_hist.png")
    plt.close(fig)