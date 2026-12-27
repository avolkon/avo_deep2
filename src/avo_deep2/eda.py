"""Разведочный анализ данных."""

import pandas as pd


def summarize(df: pd.DataFrame) -> dict:
    """Собрать сводку о размерах, типах, пропусках и дубликатах.

    Аргументы:
        df: таблица фильмов.

    Возвращает словарь с таблицами сводки.
    """
    raise NotImplementedError


def plot_eda(df: pd.DataFrame) -> None:
    """Построить распределения рейтинга и длины текстов.

    Аргументы:
        df: таблица фильмов.
    """
    raise NotImplementedError
