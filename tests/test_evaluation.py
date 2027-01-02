"""Тесты метрик."""

import numpy as np

from avo_deep2.evaluation import regression_metrics


def test_regression_metrics_manual():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.5, 2.0, 2.0])
    m = regression_metrics(y, pred)
    assert abs(m["mae"] - (0.5 + 0 + 1.0) / 3) < 1e-6
    assert abs(m["mse"] - (0.25 + 0 + 1.0) / 3) < 1e-6