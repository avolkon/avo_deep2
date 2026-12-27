"""Обучение рекуррентной сети и получение прогнозов."""

import numpy as np


def train_model(model, train_loader, val_loader, config: dict) -> dict:
    """Обучить модель с ранней остановкой и лучшим чекпоинтом.

    Аргументы:
        model: нейронная сеть.
        train_loader: пакеты обучающей выборки.
        val_loader: пакеты валидационной выборки.
        config: параметры обучения.

    Возвращает историю обучения и лучшие метрики.
    """
    raise NotImplementedError


def predict(model, loader) -> np.ndarray:
    """Получить прогнозы модели.

    Аргументы:
        model: обученная нейронная сеть.
        loader: пакеты данных.

    Возвращает массив прогнозов.
    """
    raise NotImplementedError
