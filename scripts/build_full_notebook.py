#!/usr/bin/env python3
"""Собрать notebooks/avo_deep2.ipynb по ТЗ."""

from __future__ import annotations

import json
from pathlib import Path

from notebook_cell_specs import (
    BASELINE_TABLE,
    BIGRU_TRAIN,
    CLEAN,
    COMPARE_VAL,
    CONCLUSIONS_CODE,
    EDA_MISSING,
    EDA_OVERVIEW,
    EDA_TARGET,
    EDA_TEXT_TYPE,
    ERROR_ANALYSIS,
    GRU_TRAIN,
    IMPORTS_AND_CONFIG,
    LOAD_DATA,
    M0,
    M1,
    M2,
    PREPROCESS_DEMO,
    RNN_MODEL_CODE,
    RNN_SETUP,
    SPLIT,
    TEST_EVAL,
    VOCAB,
)
from notebook_markdown_templates import (
    CONCLUSIONS_MD,
    INTRO,
    PREPROCESS_MD,
    SECTION_2_PRE,
    TEMPLATES,
    VECTOR_MD,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "avo_deep2.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(body: str, avo_id: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {"avo_id": avo_id},
        "source": [line + "\n" for line in body.strip().splitlines()],
        "outputs": [],
        "execution_count": None,
    }


def note_cell(avo_id: str) -> dict:
    template = TEMPLATES.get(avo_id, lambda _: "")
    placeholder = template("")
    return md_cell(
        placeholder
        if placeholder
        else f"*(Заметка `{avo_id}` — заполнится после прогона.)*"
    )


def pair(body: str, avo_id: str) -> list[dict]:
    return [code_cell(body, avo_id), note_cell(avo_id)]


def build() -> dict:
    cells: list[dict] = []
    cells.append(md_cell(INTRO))
    cells.extend(pair(IMPORTS_AND_CONFIG, "imports"))
    cells.append(md_cell(SECTION_2_PRE))
    cells.extend(pair(LOAD_DATA, "load"))
    cells.extend(pair(EDA_OVERVIEW, "eda_overview"))
    cells.extend(pair(EDA_MISSING, "eda_missing"))
    cells.extend(pair(EDA_TARGET, "eda_target"))
    cells.extend(pair(EDA_TEXT_TYPE, "eda_text"))
    cells.extend(pair(CLEAN, "clean"))
    cells.extend(pair(SPLIT, "split"))
    cells.extend(pair(PREPROCESS_DEMO, "preprocess"))
    cells.append(md_cell(PREPROCESS_MD))
    cells.extend(pair(VOCAB, "vocab"))
    cells.extend(pair(M0, "m0"))
    cells.extend(pair(M1, "m1"))
    cells.extend(pair(M2, "m2"))
    cells.extend(pair(BASELINE_TABLE, "baseline_table"))
    cells.append(md_cell(VECTOR_MD))
    cells.extend(pair(RNN_SETUP, "embed"))
    cells.extend(pair(RNN_MODEL_CODE, "rnn_arch"))
    cells.extend(pair(GRU_TRAIN, "gru"))
    cells.extend(pair(BIGRU_TRAIN, "bigru"))
    cells.extend(pair(COMPARE_VAL, "compare_val"))
    cells.extend(pair(TEST_EVAL, "test"))
    cells.extend(pair(ERROR_ANALYSIS, "errors"))
    cells.append(md_cell(CONCLUSIONS_MD))
    cells.extend(pair(CONCLUSIONS_CODE, "conclusions"))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def main() -> None:
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        import nbformat
        from nbformat.validator import normalize

        import uuid

        normalized = nbformat.from_dict(nb)
        for cell in normalized.cells:
            if not cell.get("id"):
                cell["id"] = uuid.uuid4().hex[:12]
        normalize(normalized)
        OUT.write_text(nbformat.writes(normalized), encoding="utf-8")
    except ImportError:
        OUT.write_text(
            json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"written {OUT}, code cells: {n_code}, total: {len(nb['cells'])}")


if __name__ == "__main__":
    main()