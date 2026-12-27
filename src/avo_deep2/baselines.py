"""Классические базовые модели регрессии."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from avo_deep2 import config
from avo_deep2.evaluation import regression_metrics


ALPHAS = (0.1, 1.0, 10.0)


@dataclass
class BaselineBundle:
    """Обученные классические модели и метрики."""

    models: dict = field(default_factory=dict)
    val_metrics: dict = field(default_factory=dict)
    best_alpha: dict = field(default_factory=dict)


def _fit_ridge(
    train_x,
    train_y: np.ndarray,
    val_x,
    val_y: np.ndarray,
) -> tuple[Pipeline, float, dict]:
    best_alpha = ALPHAS[0]
    best_metrics = None
    best_model = None
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha, random_state=config.SEED)
        model.fit(train_x, train_y)
        pred = model.predict(val_x)
        metrics = regression_metrics(val_y, pred)
        if best_metrics is None or metrics["mae"] < best_metrics["mae"]:
            best_metrics = metrics
            best_alpha = alpha
            best_model = model
    assert best_model is not None and best_metrics is not None
    pipe = Pipeline([("model", best_model)])
    return pipe, best_alpha, best_metrics


def fit_baselines(train: pd.DataFrame, val: pd.DataFrame) -> BaselineBundle:
    """Обучить константные модели и Ridge на TF-IDF.

    Аргументы:
        train: обучающая выборка.
        val: валидационная выборка для подбора alpha.

    Возвращает словарь обученных моделей и их метрик.
    """
    y_train = train[config.TARGET].to_numpy(dtype=np.float64)
    y_val = val[config.TARGET].to_numpy(dtype=np.float64)
    bundle = BaselineBundle()

    for strategy, name in (("mean", "M0_mean"), ("median", "M0_median")):
        model = DummyRegressor(strategy=strategy)
        model.fit(np.zeros((len(train), 1)), y_train)
        pred = model.predict(np.zeros((len(val), 1)))
        bundle.models[name] = model
        bundle.val_metrics[name] = regression_metrics(y_val, pred)

    texts_train = train[config.TEXT_COLUMN].astype(str)
    texts_val = val[config.TEXT_COLUMN].astype(str)
    best_alpha = ALPHAS[0]
    best_metrics = None
    best_m1 = None
    for alpha in ALPHAS:
        trial = Pipeline(
            [
                ("tfidf", TfidfVectorizer(
                    min_df=2,
                    max_features=100_000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )),
                ("ridge", Ridge(alpha=alpha, random_state=config.SEED)),
            ]
        )
        trial.fit(texts_train, y_train)
        pred = trial.predict(texts_val)
        metrics = regression_metrics(y_val, pred)
        if best_metrics is None or metrics["mae"] < best_metrics["mae"]:
            best_metrics = metrics
            best_alpha = alpha
            best_m1 = trial
    bundle.models["M1_tfidf_plot"] = best_m1
    bundle.best_alpha["M1_tfidf_plot"] = best_alpha
    bundle.val_metrics["M1_tfidf_plot"] = best_metrics
    tfidf = bundle.models["M1_tfidf_plot"].named_steps["tfidf"]
    x_train = tfidf.transform(texts_train)
    x_val = tfidf.transform(texts_val)

    meta_train = (
        train["type"].fillna("").astype(str)
        + " "
        + train["genre"].fillna("").astype(str)
    )
    meta_val = (
        val["type"].fillna("").astype(str)
        + " "
        + val["genre"].fillna("").astype(str)
    )
    tfidf_meta = TfidfVectorizer(
        min_df=2,
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    meta_x_train = tfidf_meta.fit_transform(meta_train)
    meta_x_val = tfidf_meta.transform(meta_val)
    from scipy import sparse

    x_train2 = sparse.hstack([x_train, meta_x_train])
    x_val2 = sparse.hstack([x_val, meta_x_val])
    pipe2, alpha2, metrics2 = _fit_ridge(x_train2, y_train, x_val2, y_val)
    bundle.models["M2_tfidf_extra"] = {
        "tfidf_plot": tfidf,
        "tfidf_meta": tfidf_meta,
        "ridge": pipe2.named_steps["model"],
    }
    bundle.best_alpha["M2_tfidf_extra"] = alpha2
    bundle.val_metrics["M2_tfidf_extra"] = metrics2
    return bundle


def predict_baseline(name: str, model_obj, frame: pd.DataFrame) -> np.ndarray:
    """Получить прогнозы классической модели."""
    if name.startswith("M0"):
        return model_obj.predict(np.zeros((len(frame), 1)))
    if name == "M1_tfidf_plot":
        return model_obj.predict(frame[config.TEXT_COLUMN].astype(str))
    if name == "M2_tfidf_extra":
        from scipy import sparse

        tfidf_plot = model_obj["tfidf_plot"]
        tfidf_meta = model_obj["tfidf_meta"]
        ridge = model_obj["ridge"]
        x = tfidf_plot.transform(frame[config.TEXT_COLUMN].astype(str))
        meta = (
            frame["type"].fillna("").astype(str)
            + " "
            + frame["genre"].fillna("").astype(str)
        )
        x_meta = tfidf_meta.transform(meta)
        x_full = sparse.hstack([x, x_meta])
        return ridge.predict(x_full)
    raise KeyError(name)