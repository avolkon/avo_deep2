# avo_deep2 — прогнозирование рейтинга IMDb

Учебный проект Яндекс Практикума (вариант 2): регрессия `imdb_rating` по русскоязычному сюжету фильма.

## Состояние

- Пакет `src/avo_deep2/`: загрузка данных, EDA, групповое разбиение, TF-IDF+Ridge, GRU/BiGRU (PyTorch), CLI.
- Тесты: `PYTHONPATH=src python3 -m pytest tests/ -q` (12 тестов).
- Итоговый ноутбук: `notebooks/avo_deep2.ipynb` (монолит для Kaggle).
- Эталон метрик (CPU, зеркало HF): `artifacts/dev_results.json` (не в git).

## Данные

Kaggle: [Movie plots from Wikipedia in Russian](https://www.kaggle.com/datasets/maksimpotorochin/movie-plots-from-wikipedia-in-russian).

В разработке на VM использовалось публичное зеркало Hugging Face (`B1KO1L/...`, 41 955 строк). Оригинал Kaggle v7 — 44 105 строк; на Kaggle в ноутбуке подключается официальный датасет.

## Запуск разработки

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m avo_deep2.cli --data data/films_data.csv --output artifacts/dev_results.json
```

На CPU для RNN автоматически берётся 10 % train (см. `pipeline.run` и `Разработка/Открытые_вопросы.md`, В5).

Быстрый сбор метрик:

```bash
python3 scripts/collect_metrics.py
```

## Kaggle

1. Новый Notebook → Add Input → датасет `movie-plots-from-wikipedia-in-russian`.
2. Accelerator: GPU.
3. Save & Run All для `notebooks/avo_deep2.ipynb` (файл скопировать или взять из репозитория).
4. Запасной путь: секрет `KAGGLE_API_TOKEN` (в коде — пустой плейсхолдер).

Ориентир времени: до ~15 мин на GPU при полном train.

## Документация

См. каталог `Разработка/` (ТЗ, техдизайн, плейбук, открытые вопросы).