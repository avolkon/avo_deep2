#!/usr/bin/env python3
"""Собрать notebooks/avo_deep2.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_deep2.ipynb"
METRICS = ROOT / "artifacts" / "dev_results.json"


def load_metrics_snippet() -> str:
    if METRICS.is_file():
        data = json.loads(METRICS.read_text(encoding="utf-8"))
        return json.dumps(data.get("val_metrics", []), ensure_ascii=False, indent=2)
    return "[]"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code(title: str, body: str) -> dict:
    src = f"# @title {title}\n{body.strip()}\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
        "outputs": [],
        "execution_count": None,
    }


def main() -> None:
    metrics_hint = load_metrics_snippet()
    cells = [
        md(
            "# Прогнозирование рейтинга IMDb по сюжету (вариант 2)\n\n"
            "Анастасия Волконская, М25-555."
        ),
        code(
            "§1.1: Импорты, seed и конфигурация",
            """
import hashlib
import os
import re
import subprocess
import tempfile
import unicodedata
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from scipy import sparse
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "imdb_rating"
TEXT_COLUMN = "plot"
np.random.seed(SEED)
torch.manual_seed(SEED)
# --- МЕСТО ДЛЯ ТОКЕНА KAGGLE (запасная загрузка) ---
KAGGLE_TOKEN_NAME = "KAGGLE_API_TOKEN"
KAGGLE_TOKEN_PLACEHOLDER = ""
# ------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
""",
        ),
    ]
    with open(ROOT / "scripts" / "notebook_body.py", encoding="utf-8") as fh:
        body = fh.read()
    cells.append(md("Далее — полный автономный пайплайн: данные, EDA, модели."))
    cells.append(code("§2–12: Полный пайплайн", body))
    cells.append(
        md(
            "## Сверка с эталоном разработки (CPU)\n\n"
            f"Ожидаемые validation-метрики из прогона в репозитории:\n\n"
            f"```json\n{metrics_hint}\n```\n\n"
            "> **Решение:** на Kaggle с GPU обучаем RNN на полном train; "
            "на CPU допустима подвыборка train (см. комментарии в коде)."
        )
    )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()