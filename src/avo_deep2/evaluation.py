"""Метрики регрессии и анализ ошибок."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Вычислить MAE и MSE.

    Аргументы:
        y_true: истинные значения.
        y_pred: прогнозы.

    Возвращает словарь с метриками.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def _rating_bin(rating: float) -> str:
    if rating < 4:
        return "<4"
    if rating < 6:
        return "4–6"
    if rating < 8:
        return "6–8"
    return "8+"


def analyze_errors(df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Разобрать ошибки по рейтингу, типам, жанрам и длине текста.

    Аргументы:
        df: таблица с объектами и истинным рейтингом.
        y_pred: прогнозы модели.

    Возвращает словарь с таблицами ошибок.
    """
    work = df.copy()
    work["y_pred"] = y_pred
    work["residual"] = work["y_pred"] - work["imdb_rating"]
    work["abs_err"] = work["residual"].abs()

    by_rating = (
        work.assign(bin=work["imdb_rating"].map(_rating_bin))
        .groupby("bin", observed=True)
        .agg(
            count=("imdb_rating", "size"),
            mae=("abs_err", "mean"),
            mse=("residual", lambda s: float((s ** 2).mean())),
        )
        .reset_index()
    )

    by_type = (
        work.groupby("type", observed=True)
        .agg(
            count=("imdb_rating", "size"),
            mae=("abs_err", "mean"),
            mse=("residual", lambda s: float((s ** 2).mean())),
        )
        .reset_index()
        .sort_values("mae", ascending=False)
    )

    work["text_len"] = work["plot"].astype(str).str.len()
    work["len_q"] = pd.qcut(
        work["text_len"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"],
        duplicates="drop",
    )
    by_len = (
        work.groupby("len_q", observed=True)
        .agg(
            count=("imdb_rating", "size"),
            mae=("abs_err", "mean"),
            mse=("residual", lambda s: float((s ** 2).mean())),
        )
        .reset_index()
    )

    genre_rows = []
    for _, row in work.iterrows():
        genres = str(row.get("genre", "") or "").split(",")
        for g in genres:
            g = g.strip()
            if g:
                genre_rows.append(
                    {
                        "genre": g,
                        "abs_err": row["abs_err"],
                        "residual": row["residual"],
                    }
                )
    genre_df = pd.DataFrame(genre_rows)
    if len(genre_df):
        top_genres = (
            genre_df["genre"]
            .value_counts()
            .head(15)
            .index.tolist()
        )
        genre_df = genre_df[genre_df["genre"].isin(top_genres)]
        by_genre = (
            genre_df.groupby("genre", observed=True)
            .agg(
                count=("abs_err", "size"),
                mae=("abs_err", "mean"),
                mse=("residual", lambda s: float((s ** 2).mean())),
            )
            .reset_index()
            .sort_values("mae", ascending=False)
        )
    else:
        by_genre = pd.DataFrame(columns=["genre", "count", "mae", "mse"])

    worst_high = work.nlargest(5, "residual")[
        ["title", "imdb_rating", "y_pred", "plot"]
    ]
    worst_low = work.nsmallest(5, "residual")[
        ["title", "imdb_rating", "y_pred", "plot"]
    ]

    return {
        "by_rating": by_rating,
        "by_type": by_type,
        "by_genre": by_genre,
        "by_len": by_len,
        "worst_over": worst_high,
        "worst_under": worst_low,
    }