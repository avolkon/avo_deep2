"""Единая конфигурация проекта.

Все параметры ниже, не заданные курсом, являются проектными решениями.
"""

SEED = 42

DATASET_REF = "maksimpotorochin/movie-plots-from-wikipedia-in-russian"
DATASET_VERSION = 7
DATA_FILE = "films_data.csv"
KAGGLE_INPUT_DIR = "/kaggle/input"
KAGGLE_ROW_COUNT = 45812
KAGGLE_SHA256_PREFIX = (
    "b74c9e20a057dc436693dc044674564ba51c04d7465662"
)
COLUMNS = ("title", "type", "genre", "imdb_rating", "summary", "plot")
TARGET = "imdb_rating"
TEXT_COLUMN = "plot"

# SHA-256 файла будет записан после первой загрузки данных.
DATA_SHA256 = None

# --- МЕСТО ДЛЯ ТОКЕНА KAGGLE (запасная загрузка через Kaggle API) ---
# Оставить пустым: токен не записывается в код.
# Значение читается только из переменной окружения или секрета
# с именем KAGGLE_TOKEN_NAME.
KAGGLE_TOKEN_NAME = "KAGGLE_API_TOKEN"
KAGGLE_TOKEN_PLACEHOLDER = ""
# ---------------------------------------------------------------------

TEST_SIZE = 0.15
VAL_SIZE = 0.15

VOCAB_SIZE = 30000
MIN_FREQ = 2
MAX_LEN = 256
PAD_ID = 0
UNK_ID = 1

EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 2e-4
BATCH_SIZE = 64
MAX_EPOCHS = 8
PATIENCE = 3
