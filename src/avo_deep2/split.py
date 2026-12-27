"""Очистка данных и разбиение без утечек."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from avo_deep2 import config
from avo_deep2.text import tokenize


def _normalize_key(value: object) -> str:
    """Нормализовать строку для группировки."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _build_groups(df: pd.DataFrame) -> np.ndarray:
    """Построить метки групп по сюжету и названию."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    plot_to_idx: dict[str, int] = {}
    title_to_idx: dict[str, int] = {}
    for i in range(n):
        row = df.iloc[i]
        idx = i
        plot_key = _normalize_key(row.get("plot"))
        if plot_key:
            if plot_key in plot_to_idx:
                union(idx, plot_to_idx[plot_key])
            else:
                plot_to_idx[plot_key] = idx
        title_key = _normalize_key(row.get("title"))
        if title_key:
            if title_key in title_to_idx:
                union(idx, title_to_idx[title_key])
            else:
                title_to_idx[title_key] = idx

    groups = np.array([find(i) for i in range(n)], dtype=np.int64)
    return groups


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Удалить строки без рейтинга или сюжета и полные дубликаты.

    Аргументы:
        df: исходная таблица.

    Возвращает очищенную таблицу.
    """
    log = []
    work = df.copy()
    log.append(("исходные строки", len(work)))

    work["imdb_rating"] = pd.to_numeric(work["imdb_rating"], errors="coerce")
    before = len(work)
    work = work[work["imdb_rating"].notna()]
    work = work[np.isfinite(work["imdb_rating"])]
    log.append(("удалено без числового рейтинга", before - len(work)))

    zero_count = int((work["imdb_rating"] == 0).sum())
    log.append(("нулевых рейтингов сохранено", zero_count))

    before = len(work)
    work = work[work["plot"].notna()]
    work = work[work["plot"].astype(str).str.strip() != ""]
    log.append(("удалено без сюжета", before - len(work)))

    before = len(work)
    nonempty = work["plot"].map(lambda x: len(tokenize(str(x))) > 0)
    work = work[nonempty]
    log.append(("удалено с пустым сюжетом после токенизации", before - len(work)))

    before = len(work)
    work = work.drop_duplicates()
    log.append(("удалено полных дубликатов", before - len(work)))

    work = work.reset_index(drop=True)
    log_df = pd.DataFrame(log, columns=["шаг", "значение"])
    work.attrs["cleaning_log"] = log_df
    return work


def make_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Разделить данные на train, validation и test по группам.

    Аргументы:
        df: очищенная таблица.

    Возвращает словарь с выборками train, val и test.
    """
    groups = _build_groups(df)
    gss_test = GroupShuffleSplit(
        n_splits=1,
        test_size=config.TEST_SIZE,
        random_state=config.SEED,
    )
    idx = np.arange(len(df))
    train_val_idx, test_idx = next(gss_test.split(idx, groups=groups))
    groups_tv = groups[train_val_idx]
    rel_val = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    gss_val = GroupShuffleSplit(
        n_splits=1,
        test_size=rel_val,
        random_state=config.SEED,
    )
    tr_rel, val_rel = next(gss_val.split(train_val_idx, groups=groups_tv))
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[val_rel]

    splits = {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "val": df.iloc[val_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
        "__meta__": {
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "groups": groups,
        },
    }
    return splits


def check_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Проверить отсутствие пересечений между выборками.

    Аргументы:
        splits: словарь с выборками.
    """
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    for name, part in (("train", train), ("val", val), ("test", test)):
        if part[config.TARGET].isna().any():
            raise ValueError(f"В {name} есть пропуски целевого признака")

    meta = splits.get("__meta__", {})
    idx_sets = {
        "train": set(meta.get("train_idx", [])),
        "val": set(meta.get("val_idx", [])),
        "test": set(meta.get("test_idx", [])),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = idx_sets[a] & idx_sets[b]
        if overlap:
            raise ValueError(
                f"Пересечение индексов между {a} и {b}: {len(overlap)}"
            )

    def plot_keys(frame: pd.DataFrame) -> set[str]:
        keys = {_normalize_key(v) for v in frame["plot"]}
        keys.discard("")
        return keys

    def title_keys(frame: pd.DataFrame) -> set[str]:
        keys = {_normalize_key(v) for v in frame["title"]}
        keys.discard("")
        return keys

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        po = plot_keys(splits[a]) & plot_keys(splits[b])
        if po:
            raise ValueError(
                f"Общие нормализованные сюжеты между {a} и {b}: {len(po)}"
            )
        to = title_keys(splits[a]) & title_keys(splits[b])
        if to:
            raise ValueError(
                f"Общие нормализованные названия между {a} и {b}: {len(to)}"
            )