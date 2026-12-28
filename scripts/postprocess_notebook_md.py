#!/usr/bin/env python3
"""Обновить markdown-заметки по выводам выполненного ноутбука."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from notebook_markdown_templates import TEMPLATES

ROOT = Path(__file__).resolve().parents[1]


def output_text(cell: dict) -> str:
    parts = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            parts.append("".join(out.get("text", [])))
        if out.get("output_type") == "execute_result":
            data = out.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
        if out.get("output_type") == "display_data":
            data = out.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
    return "\n".join(parts)


def main(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    i = 0
    while i < len(cells):
        cell = cells[i]
        if cell["cell_type"] == "code":
            avo_id = cell.get("metadata", {}).get("avo_id")
            if avo_id and avo_id in TEMPLATES and i + 1 < len(cells):
                text = output_text(cell)
                md = TEMPLATES[avo_id](text)
                if cells[i + 1]["cell_type"] == "markdown":
                    cells[i + 1]["source"] = [
                        line + "\n" for line in md.splitlines()
                    ]
        i += 1
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("updated markdown notes in", path)


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "avo_deep2.ipynb"
    main(p)