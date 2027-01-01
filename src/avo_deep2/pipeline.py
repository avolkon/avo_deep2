"""Единый конвейер обучения и оценки моделей."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from avo_deep2 import config
from avo_deep2.baselines import (
    BaselineBundle,
    fit_baselines,
    predict_baseline,
)
from avo_deep2.data import load_data, resolve_data
from avo_deep2.evaluation import analyze_errors, regression_metrics
from avo_deep2.models import RecurrentRegressor
from avo_deep2.split import check_splits, filter_rows, make_splits
from avo_deep2.text import Vocabulary
from avo_deep2.train import make_loader, predict, train_model


def set_seed(seed: int) -> None:
    """Зафиксировать генераторы случайных чисел.

    Аргументы:
        seed: значение для инициализации генераторов.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _subsample_train(
    train: pd.DataFrame,
    fraction: float,
) -> pd.DataFrame:
    n = max(500, int(len(train) * fraction))
    n = min(n, len(train))
    return train.sample(n=n, random_state=config.SEED).reset_index(drop=True)


def _train_rnn(
    name: str,
    bidirectional: bool,
    train: pd.DataFrame,
    val: pd.DataFrame,
    vocab: Vocabulary,
    max_epochs: int,
) -> dict:
    y_train = train[config.TARGET].to_numpy(dtype=np.float64)
    y_val = val[config.TARGET].to_numpy(dtype=np.float64)
    y_mean = float(y_train.mean())
    y_std = float(y_train.std()) or 1.0

    batch_size = config.BATCH_SIZE
    emb_dim = config.EMBEDDING_DIM
    hidden_dim = config.HIDDEN_DIM
    dropout = config.DROPOUT
    if max_epochs <= 2:
        batch_size = 128
        emb_dim = 32
        hidden_dim = 32
        dropout = 0.1
    tr_loader = make_loader(
        train[config.TEXT_COLUMN].astype(str).tolist(),
        y_train,
        vocab,
        batch_size,
        shuffle=True,
        y_mean=y_mean,
        y_std=y_std,
    )
    va_loader = make_loader(
        val[config.TEXT_COLUMN].astype(str).tolist(),
        y_val,
        vocab,
        batch_size,
        shuffle=False,
        y_mean=y_mean,
        y_std=y_std,
    )
    model = RecurrentRegressor(
        vocab_size=vocab.size,
        embedding_dim=emb_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        bidirectional=bidirectional,
    )
    started = time.time()
    info = train_model(
        model,
        tr_loader,
        va_loader,
        {
            "y_mean": y_mean,
            "y_std": y_std,
            "max_epochs": max_epochs,
        },
    )
    info["train_seconds"] = time.time() - started
    info["n_params"] = sum(p.numel() for p in model.parameters())
    val_pred = predict(model, va_loader)
    info["val_metrics"] = regression_metrics(y_val, val_pred)
    info["model"] = model
    info["y_mean"] = y_mean
    info["y_std"] = y_std
    info["name"] = name
    return info


def run(data_path: str | None = None, smoke: bool = False) -> dict:
    """Выполнить полный конвейер.

    Аргументы:
        data_path: явный путь к CSV (только для локального прогона CLI).
        smoke: короткая проверка на малой части данных.

    Возвращает модели, прогнозы и таблицы результатов.
    """
    set_seed(config.SEED)
    timings: dict[str, float] = {}
    t0 = time.time()

    if data_path:
        path = Path(data_path).resolve()
    else:
        path = resolve_data()
    df = load_data(path)
    timings["load_seconds"] = time.time() - t0

    cleaned = filter_rows(df)
    splits = make_splits(cleaned)
    check_splits(splits)
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    max_epochs = 2 if smoke else config.MAX_EPOCHS
    rnn_train = train
    rnn_subsample = False
    if smoke:
        train = _subsample_train(train, 0.05)
        val = val.sample(
            n=min(800, len(val)),
            random_state=config.SEED,
        ).reset_index(drop=True)
        rnn_train = train
        rnn_subsample = True
    elif not torch.cuda.is_available():
        # Проектное решение В5: на CPU сокращаем только train для RNN.
        rnn_train = _subsample_train(train, 0.10)
        rnn_subsample = True

    vocab = Vocabulary().fit(train[config.TEXT_COLUMN].astype(str).tolist())

    t1 = time.time()
    baselines: BaselineBundle = fit_baselines(train, val)
    timings["baselines_seconds"] = time.time() - t1

    rnn_models = {}
    for key, bi in (("M3_gru", False), ("M4_bigru", True)):
        rnn_models[key] = _train_rnn(
            key, bi, rnn_train, val, vocab, max_epochs
        )

    val_rows = []
    for name, metrics in baselines.val_metrics.items():
        val_rows.append({"model": name, **metrics})
    for name, info in rnn_models.items():
        val_rows.append({"model": name, **info["val_metrics"]})
    val_table = pd.DataFrame(val_rows).sort_values("mae")

    best_classic = min(
        baselines.val_metrics.items(),
        key=lambda x: x[1]["mae"],
    )[0]
    best_rnn = min(
        rnn_models.items(),
        key=lambda x: x[1]["val_metrics"]["mae"],
    )[0]

    test_results = {}
    y_test = test[config.TARGET].to_numpy(dtype=np.float64)
    pred_c = predict_baseline(
        best_classic,
        baselines.models[best_classic],
        test,
    )
    test_results[best_classic] = regression_metrics(y_test, pred_c)

    rnn_info = rnn_models[best_rnn]
    te_loader = make_loader(
        test[config.TEXT_COLUMN].astype(str).tolist(),
        y_test,
        vocab,
        config.BATCH_SIZE,
        shuffle=False,
        y_mean=rnn_info["y_mean"],
        y_std=rnn_info["y_std"],
    )
    pred_r = predict(rnn_info["model"], te_loader)
    test_results[best_rnn] = regression_metrics(y_test, pred_r)

    error_analysis = analyze_errors(val, pred_r)

    meta = load_data(path).attrs.get("avo_meta", {})
    result = {
        "data_path": str(path),
        "data_meta": meta,
        "split_sizes": {k: len(splits[k]) for k in ("train", "val", "test")},
        "cleaning_log": cleaned.attrs.get("cleaning_log"),
        "val_metrics": val_table.to_dict(orient="records"),
        "best_classic": best_classic,
        "best_rnn": best_rnn,
        "test_metrics": test_results,
        "rnn_train_info": {
            k: {
                key: v
                for key, v in info.items()
                if key not in ("model",)
            }
            for k, info in rnn_models.items()
        },
        "timings": timings,
        "smoke": smoke,
        "rnn_train_rows": len(rnn_train),
        "rnn_train_subsample": rnn_subsample,
        "device": str(
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ),
        "vocab_size": vocab.size,
        "error_analysis_keys": list(error_analysis.keys()),
    }
    result["_models"] = {
        "baselines": baselines,
        "rnn": rnn_models,
        "vocab": vocab,
    }
    result["_error_analysis"] = error_analysis
    return result


def save_results(result: dict, output: Path) -> None:
    """Сохранить сериализуемую часть результата в JSON."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        k: v
        for k, v in result.items()
        if not k.startswith("_")
    }
    if isinstance(payload.get("cleaning_log"), pd.DataFrame):
        payload["cleaning_log"] = payload["cleaning_log"].to_dict(
            orient="records"
        )
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)