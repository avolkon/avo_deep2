# Данные

Источник: [Movie plots from Wikipedia in Russian](https://www.kaggle.com/datasets/maksimpotorochin/movie-plots-from-wikipedia-in-russian), датасет указан в уроке Яндекс Практикума.

| Параметр | Значение |
|---|---|
| Идентификатор | `maksimpotorochin/movie-plots-from-wikipedia-in-russian` |
| Файл | `films_data.csv` |
| Размер | 143,65 MB (143 647 217 байт) |
| Версия | 7 |
| Лицензия | CC BY-SA 3.0 |
| Число строк | Будет определено после первой загрузки |
| SHA-256 | Будет записан после первой загрузки |

| Столбец | Описание |
|---|---|
| `title` | Название |
| `type` | Тип: film, animated film, animated series, tv film, tv series |
| `genre` | Жанр |
| `imdb_rating` | Рейтинг IMDb, целевой признак варианта 2 |
| `summary` | Краткое содержание |
| `plot` | Сюжет |

## Загрузка
1. **Основной способ:** на Kaggle подключить датасет через Input, затем Add Input. Ноутбук сам находит `films_data.csv` в `/kaggle/input/...`.
2. **Запасной способ:** скачивание через Kaggle API. Токен An предоставит позднее; он читается из переменной окружения или секрета `KAGGLE_API_TOKEN` и не записывается в файлы.

```bash
kaggle datasets download maksimpotorochin/movie-plots-from-wikipedia-in-russian/7 -p data --unzip
```

Файл больше ограничения GitHub на размер одного объекта (100 MB), поэтому локальная копия `data/films_data.csv` исключена через `.gitignore`.
