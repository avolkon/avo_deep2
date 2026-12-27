"""Командный интерфейс для воспроизведения результатов разработки."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from avo_deep2.pipeline import run, save_results


def main() -> None:
    """Запустить конвейер из командной строки и сохранить результаты."""
    parser = argparse.ArgumentParser(
        description="Полный прогон avo_deep2 (вариант 2, регрессия imdb_rating)",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Локальный путь к films_data.csv (только разработка)",
    )
    parser.add_argument(
        "--output",
        default="artifacts/dev_results.json",
        help="Файл для сохранения метрик",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Короткий прогон на подвыборке train",
    )
    args = parser.parse_args()
    result = run(local_path=args.data, smoke=args.smoke)
    save_results(result, Path(args.output))
    brief = {
        k: result[k]
        for k in result
        if not k.startswith("_") and k != "cleaning_log"
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()