"""Очистка данных и разбиение без утечек."""

import pandas as pd


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Удалить строки без рейтинга или сюжета и полные дубликаты.

    Аргументы:
        df: исходная таблица.

    Возвращает очищенную таблицу.
    """
    raise NotImplementedError


def make_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Разделить данные на train, validation и test по группам.

    Аргументы:
        df: очищенная таблица.

    Возвращает словарь с выборками train, val и test.
    """
    raise NotImplementedError


def check_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Проверить отсутствие пересечений между выборками.

    Аргументы:
        splits: словарь с выборками.
    """
    raise NotImplementedError
