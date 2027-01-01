#!/usr/bin/env python3
"""Быстрый сбор метрик на CPU: полные baselines, компактный RNN."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avo_deep2.baselines import fit_baselines, predict_baseline
from avo_deep2.config import DATA_FILE, TARGET, TEXT_COLUMN
from avo_deep2.data import load_data
from avo_deep2.evaluation import analyze_errors, regression_metrics
from avo_deep2.models import RecurrentRegressor
from avo_deep2.pipeline import set_seed
from avo_deep2.split import check_splits, filter_rows, make_splits
from avo_deep2.text import Vocabulary
from avo_deep2.train import make_loader, predict, train_model


def main() -> None:
    set_seed(42)
    path = ROOT / "data" / DATA_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Для локального прогона положите {DATA_FILE} в data/"
        )
    raw = load_data(path)
    clean = filter_rows(raw)
    splits = make_splits(clean)
    check_splits(splits)
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]
    val_fit = val.sample(
        n=min(500, len(val)), random_state=42,
    ).reset_index(drop=True)

    bundle = fit_baselines(train, val)
    val_rows = [
        {"model": n, **m} for n, m in bundle.val_metrics.items()
    ]

    tiny_train = train.sample(
        n=min(600, len(train)), random_state=42,
    ).reset_index(drop=True)
    vocab = Vocabulary().fit(tiny_train[TEXT_COLUMN].astype(str).tolist())
    y_tr = tiny_train[TARGET].to_numpy(float)
    y_va = val_fit[TARGET].to_numpy(float)
    y_mean = float(y_tr.mean())
    y_std = float(y_tr.std()) or 1.0

    rnn_val = {}
    rnn_models = {}
    for name, bi in (("M3_gru", False), ("M4_bigru", True)):
        model = RecurrentRegressor(
            vocab.size,
            embedding_dim=32,
            hidden_dim=32,
            dropout=0.1,
            bidirectional=bi,
        )
        tr_loader = make_loader(
            tiny_train[TEXT_COLUMN].astype(str).tolist(),
            y_tr,
            vocab,
            64,
            True,
            y_mean,
            y_std,
        )
        va_loader = make_loader(
            val_fit[TEXT_COLUMN].astype(str).tolist(),
            y_va,
            vocab,
            64,
            False,
            y_mean,
            y_std,
        )
        train_model(
            model,
            tr_loader,
            va_loader,
            {
                "y_mean": y_mean,
                "y_std": y_std,
                "max_epochs": 2,
                "patience": 1,
            },
        )
        pred = predict(model, va_loader)
        m = regression_metrics(y_va, pred)
        rnn_val[name] = m
        rnn_models[name] = model
        val_rows.append({"model": name, **m})

    best_c = min(bundle.val_metrics.items(), key=lambda x: x[1]["mae"])[0]
    best_r = min(rnn_val.items(), key=lambda x: x[1]["mae"])[0]
    y_te = test[TARGET].to_numpy(float)
    pred_c = predict_baseline(best_c, bundle.models[best_c], test)
    test_c = regression_metrics(y_te, pred_c)

    te_loader = make_loader(
        test[TEXT_COLUMN].astype(str).tolist(),
        y_te,
        vocab,
        64,
        False,
        y_mean,
        y_std,
    )
    pred_r = predict(rnn_models[best_r], te_loader)
    test_r = regression_metrics(y_te, pred_r)

    out = {
        "data_rows_raw": len(raw),
        "data_rows_clean": len(clean),
        "split_sizes": {k: len(splits[k]) for k in ("train", "val", "test")},
        "val_metrics": val_rows,
        "best_classic": best_c,
        "best_rnn": best_r,
        "test_metrics": {best_c: test_c, best_r: test_r},
        "note": (
            "Baselines на полном train; RNN на 600 строках train, "
            "2 эпохи, CPU — для полного train нужен GPU на Kaggle."
        ),
    }
    dest = ROOT / "artifacts" / "dev_results.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()