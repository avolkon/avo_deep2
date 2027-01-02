#!/usr/bin/env python3
"""Pyflakes по склейке всех code-ячеек ноутбука."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "avo_deep2.ipynb"


def main() -> int:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if src.startswith("# @title"):
                src = "\n".join(src.splitlines()[1:])
            parts.append(src)
    blob = "\n\n".join(parts)
    try:
        ast.parse(blob)
    except SyntaxError as exc:
        print("syntax error in merged notebook code:", exc, file=sys.stderr)
        return 1
    try:
        import pyflakes.api
        import pyflakes.checker
    except ImportError:
        print("pyflakes not installed", file=sys.stderr)
        return 1
    tree = ast.parse(blob)
    w = pyflakes.checker.Checker(tree, filename=str(NB))
    errors = list(w.messages)
    for msg in errors:
        print(msg)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())