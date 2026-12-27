"""Классические базовые модели регрессии."""

import pandas as pd


def fit_baselines(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Обучить константные модели и Ridge на TF-IDF.

    Аргументы:
        train: обучающая выборка.
        val: валидационная выборка для подбора alpha.

    Возвращает словарь обученных моделей и их метрик.
    """
    raise NotImplementedError
