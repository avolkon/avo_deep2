"""Метрики регрессии и анализ ошибок."""

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Вычислить MAE и MSE.

    Аргументы:
        y_true: истинные значения.
        y_pred: прогнозы.

    Возвращает словарь с метриками.
    """
    raise NotImplementedError


def analyze_errors(df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Разобрать ошибки по рейтингу, типам, жанрам и длине текста.

    Аргументы:
        df: таблица с объектами и истинным рейтингом.
        y_pred: прогнозы модели.

    Возвращает словарь с таблицами ошибок.
    """
    raise NotImplementedError
