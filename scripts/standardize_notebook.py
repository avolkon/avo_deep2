#!/usr/bin/env python3
"""Сборка notebooks/avo_deep2.ipynb: md из v6, код из notebook_cell_specs."""

from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path

REF = Path("/cursor/stores/bot/handoff/avo-deep2_v6_final.ipynb")
OUT = Path(__file__).resolve().parents[1] / "notebooks" / "avo_deep2.ipynb"
SPECS = Path(__file__).resolve().parent / "notebook_cell_specs.py"

_spec = importlib.util.spec_from_file_location("ncs", SPECS)
_ncs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ncs)

CODE_BY_AVO = {
    "imports": _ncs.IMPORTS_AND_CONFIG,
    "load": _ncs.LOAD_DATA,
    "eda_overview": _ncs.EDA_OVERVIEW,
    "eda_missing": _ncs.EDA_MISSING,
    "eda_target": _ncs.EDA_TARGET,
    "eda_text": _ncs.EDA_TEXT_TYPE,
    "clean": _ncs.CLEAN,
    "split": _ncs.SPLIT,
    "preprocess": _ncs.PREPROCESS_DEMO,
    "vocab": _ncs.VOCAB,
    "m0": _ncs.M0,
    "m1": _ncs.M1,
    "m2": _ncs.M2,
    "baseline_table": _ncs.BASELINE_TABLE,
    "embed": _ncs.RNN_SETUP,
    "gru": _ncs.GRU_TRAIN,
    "bigru": _ncs.BIGRU_TRAIN,
    "compare_val": _ncs.COMPARE_VAL,
    "test": _ncs.TEST_EVAL,
    "errors": _ncs.ERROR_ANALYSIS,
    "conclusions": _ncs.CONCLUSIONS_CODE,
}

MD_RNN_MID = (
    "### Функции обучения\n\n"
    "Далее — цикл с ранней остановкой по validation MAE "
    "и проверочный подсчёт числа параметров GRU."
)


def _lines(source: str) -> list[str]:
    lines = source.strip().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(src),
        "id": uuid.uuid4().hex[:12],
    }


def _code_cell(body: str, avo_id: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {"avo_id": avo_id},
        "source": _lines(body),
        "outputs": [],
        "execution_count": None,
        "id": uuid.uuid4().hex[:12],
    }


def build() -> dict:
    ref = json.loads(REF.read_text(encoding="utf-8"))
    cells: list[dict] = []
    for cell in ref["cells"]:
        if cell["cell_type"] == "markdown":
            cells.append(_md_cell("".join(cell["source"])))
            continue
        avo_id = cell.get("metadata", {}).get("avo_id", "")
        if avo_id == "rnn_arch":
            cells.append(
                _code_cell(_ncs.RNN_DATASET_CODE, "rnn_dataset")
            )
            cells.append(_md_cell(MD_RNN_MID))
            cells.append(_code_cell(_ncs.RNN_TRAIN_CODE, "rnn_train_fn"))
            continue
        body = CODE_BY_AVO.get(avo_id)
        if body is None:
            body = "".join(cell["source"])
        cells.append(_code_cell(body, avo_id))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": ref.get("metadata", {}),
        "cells": cells,
    }


def main() -> None:
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"written {OUT}, cells {len(nb['cells'])}, code {n_code}")


if __name__ == "__main__":
    main()