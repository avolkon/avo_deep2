"""Спецификации ячеек ноутбука avo_deep2 (код без импортов в теле §1)."""

# pylint: disable=line-too-long

IMPORTS_AND_CONFIG = r'''
# @title §1.1: Импорты, seed и конфигурация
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
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

TARGET = "imdb_rating"
TEXT_COL = "plot"
DATA_FILE = "films_data.csv"
COLUMNS = (
    "title", "type", "genre", TARGET, "summary", TEXT_COL,
)
PAD_ID, UNK_ID = 0, 1
VOCAB_SIZE = 30000
MIN_FREQ = 2

# --- МЕСТО ДЛЯ ТОКЕНА KAGGLE (запасная загрузка) ---
KAGGLE_TOKEN_NAME = "KAGGLE_API_TOKEN"
KAGGLE_TOKEN_PLACEHOLDER = ""
# ------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_GPU = torch.cuda.is_available()
MAX_LEN = 256 if USE_GPU else 128
TFIDF_MAX_FEATURES = 100_000 if USE_GPU else 50_000
RNN_BATCH = 64 if USE_GPU else 128
RNN_MAX_EPOCHS = 8 if USE_GPU else 2
print("Устройство:", DEVICE)
print("RNN будет обучаться на",
      "полном train" if USE_GPU else "подвыборке train (CPU)")
print("max_len=", MAX_LEN, "tfidf_max_features=", TFIDF_MAX_FEATURES)
print("RNN: batch=", RNN_BATCH, "max_epochs=", RNN_MAX_EPOCHS)
'''

LOAD_DATA = r'''
# @title §2.1: Загрузка films_data.csv
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_csv_path():
    """Поиск данных: Kaggle input, локально, HF, Kaggle API."""
    local = Path("data") / DATA_FILE
    if local.is_file() and local.stat().st_size > 1_000_000:
        return local, "local"
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.is_dir():
        found = list(kaggle_root.rglob(DATA_FILE))
        by_real = {}
        for path in found:
            if path.is_file():
                by_real[os.path.realpath(path)] = path
        candidates = list(by_real.values())
        if len(candidates) == 1:
            return candidates[0], "kaggle_input"
        if len(candidates) > 1:
            pref = [
                p for p in candidates
                if "movie-plots-from-wikipedia-in-russian" in str(p)
            ]
            if len(pref) == 1:
                return pref[0], "kaggle_input"
            raise FileNotFoundError(
                "Несколько films_data.csv, уточните датасет: "
                + ", ".join(str(p) for p in candidates)
            )
    cache = Path(tempfile.gettempdir()) / "avo_deep2_cache" / DATA_FILE
    if cache.is_file() and cache.stat().st_size > 1_000_000:
        return cache, "cache"
    try:
        from huggingface_hub import hf_hub_download
        import pandas as _pd
        parts = []
        for split in ("train", "validation", "test"):
            pth = hf_hub_download(
                repo_id="B1KO1L/movie-plots-from-wikipedia-in-russian",
                filename=f"data/{split}-00000-of-00001.parquet",
                repo_type="dataset",
            )
            parts.append(_pd.read_parquet(pth))
        frame = _pd.concat(parts, ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
        return cache, "huggingface_mirror"
    except Exception:
        pass
    token = os.environ.get(KAGGLE_TOKEN_NAME, "").strip()
    if not token:
        raise RuntimeError(
            "Нет films_data.csv. Подключите датасет на Kaggle или "
            f"задайте {KAGGLE_TOKEN_NAME}."
        )
    dest = cache.parent
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env[KAGGLE_TOKEN_NAME] = token
    cmd = [
        "kaggle", "datasets", "download",
        "maksimpotorochin/movie-plots-from-wikipedia-in-russian/7",
        "-p", str(dest), "--unzip",
    ]
    subprocess.run(cmd, check=True, env=env)
    return cache, "kaggle_api"

csv_path, data_source = resolve_csv_path()
df_raw = pd.read_csv(csv_path)
missing_cols = [c for c in COLUMNS if c not in df_raw.columns]
if missing_cols:
    raise ValueError(f"Нет столбцов: {missing_cols}")
file_hash = sha256_file(csv_path)
meta = pd.DataFrame({
    "параметр": ["путь", "источник", "строк", "SHA-256"],
    "значение": [str(csv_path), data_source, len(df_raw), file_hash],
})
display(meta)
'''

EDA_OVERVIEW = r'''
# @title §1.1: Обзор размера и типов
overview = pd.DataFrame({
    "показатель": ["строк", "столбцов"],
    "значение": [len(df_raw), len(df_raw.columns)],
})
display(overview)
display(df_raw.dtypes.to_frame("dtype"))
print("Первые названия:", df_raw["title"].head(3).tolist())
'''

EDA_MISSING = r'''
# @title §1.1: Пропуски и дубликаты
miss = df_raw.isna().sum().reset_index()
miss.columns = ["столбец", "пропуски"]
miss["доля_%"] = (miss["пропуски"] / len(df_raw) * 100).round(2)
display(miss)
dup = pd.DataFrame({
    "тип": ["полные дубликаты", "повторы title", "повторы plot"],
    "количество": [
        int(df_raw.duplicated().sum()),
        int(df_raw["title"].duplicated().sum()),
        int(df_raw["plot"].duplicated().sum()),
    ],
})
display(dup)
'''

EDA_TARGET = r'''
# @title §1.1: Распределение imdb_rating
ratings = pd.to_numeric(df_raw[TARGET], errors="coerce")
print(ratings.describe().round(3))
zeros = int((ratings == 0).sum())
print("Нулевых рейтингов:", zeros)
fig, ax = plt.subplots(figsize=(6, 3))
ratings.dropna().hist(bins=30, ax=ax, edgecolor="white")
ax.set_title("Распределение imdb_rating")
ax.set_xlabel("рейтинг")
plt.tight_layout()
plt.show()
'''

EDA_TEXT_TYPE = r'''
# @title §1.1: Длина сюжетов, type и genre
WORD_RE = re.compile(r"[\w\d]+", flags=re.UNICODE)


def tokenize(text):
    norm = unicodedata.normalize("NFKC", str(text or "")).lower()
    return WORD_RE.findall(norm)


plot_lens = df_raw[TEXT_COL].map(lambda t: len(tokenize(t)))
print("Длина plot (слова):\n", plot_lens.describe().round(1))
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
plot_lens.hist(bins=40, ax=axes[0], edgecolor="white")
axes[0].set_title("Длина plot")
df_raw["type"].value_counts().head(8).plot.bar(ax=axes[1])
axes[1].set_title("Топ type")
plt.tight_layout()
plt.show()
top_genres = (
    df_raw["genre"].dropna().astype(str).str.split(",")
    .explode().str.strip().value_counts().head(10)
)
display(top_genres.to_frame("частота"))
'''

CLEAN = r'''
# @title §1.2: Очистка пропусков
clean_log = []
work = df_raw.copy()
clean_log.append(("исходные строки", len(work)))
work[TARGET] = pd.to_numeric(work[TARGET], errors="coerce")
before = len(work)
work = work[work[TARGET].notna() & np.isfinite(work[TARGET])]
clean_log.append(("без числового рейтинга", before - len(work)))
before = len(work)
work = work[work[TEXT_COL].notna()]
work = work[work[TEXT_COL].astype(str).str.strip() != ""]
work = work[work[TEXT_COL].map(lambda x: len(tokenize(x)) > 0)]
clean_log.append(("без непустого plot", before - len(work)))
before = len(work)
work = work.drop_duplicates().reset_index(drop=True)
clean_log.append(("полные дубликаты", before - len(work)))
clean_log.append(("итого", len(work)))
display(pd.DataFrame(clean_log, columns=["шаг", "значение"]))
df = work
'''

SPLIT = r'''
# @title §1.2: Групповое разбиение train / val / test
def norm_key(val):
    t = str(val or "").strip().lower()
    return re.sub(r"\s+", " ", t)


def make_group_splits(frame):
    n = len(frame)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pmap, tmap = {}, {}
    for i in range(n):
        row = frame.iloc[i]
        pk = norm_key(row[TEXT_COL])
        if pk:
            if pk in pmap:
                union(i, pmap[pk])
            else:
                pmap[pk] = i
        tk = norm_key(row["title"])
        if tk:
            if tk in tmap:
                union(i, tmap[tk])
            else:
                tmap[tk] = i
    groups = np.array([find(i) for i in range(n)])
    idx = np.arange(n)
    gss_te = GroupShuffleSplit(1, test_size=0.15, random_state=SEED)
    tr_val_idx, te_idx = next(gss_te.split(idx, groups=groups))
    rel_val = 0.15 / 0.85
    gss_va = GroupShuffleSplit(1, test_size=rel_val, random_state=SEED)
    tr_rel, va_rel = next(
        gss_va.split(tr_val_idx, groups=groups[tr_val_idx])
    )
    train_idx = tr_val_idx[tr_rel]
    val_idx = tr_val_idx[va_rel]
    test_idx = te_idx
    return train_idx, val_idx, test_idx


tr_i, va_i, te_i = make_group_splits(df)
train = df.iloc[tr_i].reset_index(drop=True)
val = df.iloc[va_i].reset_index(drop=True)
test = df.iloc[te_i].reset_index(drop=True)
sizes = pd.DataFrame({
    "выборка": ["train", "val", "test"],
    "строк": [len(train), len(val), len(test)],
    "mean_rating": [
        train[TARGET].mean(),
        val[TARGET].mean(),
        test[TARGET].mean(),
    ],
})
display(sizes.round(3))

def plot_overlap(a, b):
    pa = {norm_key(x) for x in a[TEXT_COL] if norm_key(x)}
    pb = {norm_key(x) for x in b[TEXT_COL] if norm_key(x)}
    return len(pa & pb)

checks = pd.DataFrame({
    "пара": ["train∩val", "train∩test", "val∩test"],
    "общих plot": [
        plot_overlap(train, val),
        plot_overlap(train, test),
        plot_overlap(val, test),
    ],
})
display(checks)
print("Разбиение выполнено до обучения TF-IDF и словаря.")
'''

PREPROCESS_DEMO = r'''
# @title §2.1: Нормализация и токенизация (пример)
sample = df[TEXT_COL].iloc[0]
print("Фрагмент исходного plot:", str(sample)[:120], "...")
print("Токены (первые 15):", tokenize(sample)[:15])
'''

VOCAB = r'''
# @title §3.1: Словарь по train
class Vocabulary:
  """Словарь: только train, PAD=0, UNK=1."""

  def __init__(self):
    self.word2idx = {}

  @property
  def size(self):
    return len(self.word2idx) + 2

  def fit(self, texts):
    freq = {}
    for text in texts:
      for tok in tokenize(text):
        freq[tok] = freq.get(tok, 0) + 1
    items = [
      (w, c) for w, c in freq.items() if c >= MIN_FREQ
    ]
    items.sort(key=lambda x: (-x[1], x[0]))
    items = items[:VOCAB_SIZE]
    self.word2idx = {w: i + 2 for i, (w, _) in enumerate(items)}
    return self

  def encode(self, texts):
    out = []
    for text in texts:
      ids = [
        self.word2idx.get(t, UNK_ID) for t in tokenize(text)
      ][:MAX_LEN]
      out.append(ids)
    return out

vocab = Vocabulary().fit(train[TEXT_COL].astype(str).tolist())
unk_demo = vocab.encode(["слово_которого_нет в словаре"])[0][:5]
vocab_info = pd.DataFrame({
    "параметр": [
        "размер словаря", "PAD", "UNK", "max_len", "min_freq",
    ],
    "значение": [vocab.size, PAD_ID, UNK_ID, MAX_LEN, MIN_FREQ],
})
display(vocab_info)
print("Пример UNK-кодирования:", unk_demo)
'''

M0 = r'''
# @title §5.1: Baseline M0 (константный прогноз)
y_tr = train[TARGET].to_numpy(dtype=float)
y_va = val[TARGET].to_numpy(dtype=float)
y_te = test[TARGET].to_numpy(dtype=float)


def reg_metrics(y_true, y_pred):
  return {
    "mae": float(mean_absolute_error(y_true, y_pred)),
    "mse": float(mean_squared_error(y_true, y_pred)),
  }

m0_results = {}
for name, strat in (("M0_mean", "mean"), ("M0_median", "median")):
    model = DummyRegressor(strategy=strat)
    model.fit(np.zeros((len(train), 1)), y_tr)
    pred = model.predict(np.zeros((len(val), 1)))
    m0_results[name] = {**reg_metrics(y_va, pred), "model": model}
    print(name, m0_results[name])
'''

M1 = r'''
# @title §5.1: Baseline M1 (TF-IDF по plot + Ridge)
alphas = (0.1, 1.0, 10.0)
best_m1, best_m1_alpha, m1_pipe = None, None, None
for alpha in alphas:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            min_df=2, max_features=TFIDF_MAX_FEATURES,
            ngram_range=(1, 2), sublinear_tf=True,
        )),
        ("ridge", Ridge(alpha=alpha, random_state=SEED)),
    ])
    pipe.fit(train[TEXT_COL].astype(str), y_tr)
    pred = pipe.predict(val[TEXT_COL].astype(str))
    met = reg_metrics(y_va, pred)
    print(f"alpha={alpha}", met)
    if not best_m1 or met["mae"] < best_m1["mae"]:
        best_m1, best_m1_alpha, m1_pipe = met, alpha, pipe
print("Лучший alpha:", best_m1_alpha)
m1_results = {"M1_tfidf_plot": {**best_m1, "pipe": m1_pipe}}
'''

M2 = r'''
# @title §5.1: Baseline M2 (plot + type/genre, Ridge)
def meta_text(frame):
    return (
        frame["type"].fillna("").astype(str)
        + " "
        + frame["genre"].fillna("").astype(str)
    )

tfidf_plot = m1_pipe.named_steps["tfidf"]
x_tr = tfidf_plot.transform(train[TEXT_COL].astype(str))
x_va = tfidf_plot.transform(val[TEXT_COL].astype(str))
tfidf_meta = TfidfVectorizer(
    min_df=2, max_features=10_000, ngram_range=(1, 2), sublinear_tf=True,
)
m_tr = tfidf_meta.fit_transform(meta_text(train))
m_va = tfidf_meta.transform(meta_text(val))
x_tr2 = sparse.hstack([x_tr, m_tr])
x_va2 = sparse.hstack([x_va, m_va])
best_m2, best_m2_alpha, m2_ridge = None, None, None
for alpha in alphas:
    ridge = Ridge(alpha=alpha, random_state=SEED)
    ridge.fit(x_tr2, y_tr)
    pred = ridge.predict(x_va2)
    met = reg_metrics(y_va, pred)
    print(f"M2 alpha={alpha}", met)
    if not best_m2 or met["mae"] < best_m2["mae"]:
        best_m2, best_m2_alpha, m2_ridge = met, alpha, ridge
m2_bundle = (tfidf_plot, tfidf_meta, m2_ridge)
m2_results = {"M2_tfidf_meta": {**best_m2}}
print("Лучший M2 alpha:", best_m2_alpha)
'''

BASELINE_TABLE = r'''
# @title §5.2: Сводка baseline на validation
rows = []
for name, pack in m0_results.items():
    rows.append({"model": name, "mae": pack["mae"], "mse": pack["mse"]})
rows.append({
    "model": "M1_tfidf_plot",
    "mae": best_m1["mae"],
    "mse": best_m1["mse"],
})
rows.append({
    "model": "M2_tfidf_meta",
    "mae": best_m2["mae"],
    "mse": best_m2["mse"],
})
baseline_val = pd.DataFrame(rows).sort_values("mae")
display(baseline_val)
'''

EMBED_MD_PLACEHOLDER = None  # markdown only in builder

RNN_SETUP = r'''
# @title §4.1: Обучаемые эмбеддинги и подготовка последовательностей
if USE_GPU:
    rnn_train = train
    print("RNN: полный train, строк:", len(rnn_train))
else:
    n_sub = max(500, int(0.10 * len(train)))
    rnn_train = train.sample(n=n_sub, random_state=SEED).reset_index(drop=True)
    print(
        "RNN на CPU: подвыборка train",
        len(rnn_train),
        "из",
        len(train),
        "(val/test без изменений)",
    )
vocab_rnn = Vocabulary().fit(rnn_train[TEXT_COL].astype(str).tolist())
y_mean = float(rnn_train[TARGET].mean())
y_std = float(rnn_train[TARGET].std()) or 1.0
print("vocab_size=", vocab_rnn.size, "embedding_dim=128")
'''


# Continue in part 2 - RNN classes and training
RNN_MODEL_CODE = r'''
# @title §6.1: Архитектура GRU / BiGRU (PyTorch)
class SeqDataset(Dataset):
  def __init__(self, texts, targets, vocabulary):
    self.targets = torch.tensor(targets, dtype=torch.float32)
    self.seqs = vocabulary.encode(texts)

  def __len__(self):
    return len(self.targets)

  def __getitem__(self, idx):
    return self.seqs[idx], self.targets[idx]


def collate_batch(batch):
  seqs, ys = zip(*batch)
  lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
  max_len = int(lengths.max()) if seqs else 0
  tokens = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
  for i, seq in enumerate(seqs):
    if seq:
      tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
  return tokens, lengths, torch.stack(ys)


class RnnRegressor(nn.Module):
  """Embedding + GRU + линейный выход."""

  def __init__(self, vocab_size, bidirectional=False):
    super().__init__()
    self.bi = bidirectional
    self.emb = nn.Embedding(vocab_size, 128, padding_idx=PAD_ID)
    self.gru = nn.GRU(
        128, 128, batch_first=True, bidirectional=bidirectional,
    )
    out_dim = 256 if bidirectional else 128
    self.drop = nn.Dropout(0.3)
    self.fc = nn.Linear(out_dim, 1)

  def forward(self, tokens, lengths):
    emb = self.emb(tokens)
    packed = pack_padded_sequence(
        emb, lengths.clamp(min=1).cpu(),
        batch_first=True, enforce_sorted=False,
    )
    _, hidden = self.gru(packed)
    if self.bi:
      hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
    else:
      hidden = hidden[-1]
    return self.fc(self.drop(hidden)).squeeze(1)


def train_rnn(model, tr_frame, va_frame, label):
  opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
  crit = nn.MSELoss()
  y_sub = tr_frame[TARGET].to_numpy(dtype=float)
  tr_ds = SeqDataset(
      tr_frame[TEXT_COL].astype(str).tolist(), y_sub, vocab_rnn,
  )
  va_ds = SeqDataset(
      va_frame[TEXT_COL].astype(str).tolist(),
      va_frame[TARGET].to_numpy(dtype=float),
      vocab_rnn,
  )
  tr_ld = DataLoader(tr_ds, RNN_BATCH, True, collate_fn=collate_batch)
  va_ld = DataLoader(va_ds, RNN_BATCH, False, collate_fn=collate_batch)
  best_mae = float("inf")
  best_state = None
  wait = 0
  history = []
  max_epochs = RNN_MAX_EPOCHS
  patience = 1 if not USE_GPU else 2
  for epoch in range(max_epochs):
    model.train()
    losses = []
    for tok, ln, yb in tr_ld:
      tok, ln = tok.to(DEVICE), ln.to(DEVICE)
      ys = ((yb - y_mean) / y_std).to(DEVICE)
      opt.zero_grad()
      pred = model(tok, ln)
      loss = crit(pred, ys)
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      opt.step()
      losses.append(float(loss.item()))
    model.eval()
    preds, true = [], []
    with torch.no_grad():
      for tok, ln, yb in va_ld:
        tok, ln = tok.to(DEVICE), ln.to(DEVICE)
        out = model(tok, ln).cpu().numpy() * y_std + y_mean
        preds.append(out)
        true.append(yb.numpy())
    pred = np.concatenate(preds)
    true_a = np.concatenate(true)
    met = reg_metrics(true_a, pred)
    row = {
        "epoch": epoch + 1,
        "train_mse_scaled": float(np.mean(losses)),
        "val_mae": met["mae"],
        "val_mse": met["mse"],
    }
    history.append(row)
    if met["mae"] < best_mae:
      best_mae = met["mae"]
      best_state = {
          k: v.detach().cpu().clone()
          for k, v in model.state_dict().items()
      }
      wait = 0
    else:
      wait += 1
      if wait >= patience:
        break
  model.load_state_dict(best_state)
  hist_df = pd.DataFrame(history)
  n_params = sum(p.numel() for p in model.parameters())
  print(label, "параметров:", n_params, "эпох:", len(hist_df))
  display(hist_df)
  return model, met, hist_df


_demo = RnnRegressor(vocab_rnn.size, bidirectional=False)
print(
    "Модули RNN загружены; параметров GRU (демо):",
    sum(p.numel() for p in _demo.parameters()),
)
'''

GRU_TRAIN = r'''
# @title §6.1: Обучение однонаправленной GRU
torch.manual_seed(SEED)
gru_model = RnnRegressor(vocab_rnn.size, bidirectional=False).to(DEVICE)
gru_model, gru_val_met, gru_hist = train_rnn(
    gru_model, rnn_train, val, "M3_GRU",
)
print("validation:", gru_val_met)
'''

BIGRU_TRAIN = r'''
# @title §6.1: Обучение двунаправленной GRU
torch.manual_seed(SEED)
bigru_model = RnnRegressor(vocab_rnn.size, bidirectional=True).to(DEVICE)
bigru_model, bigru_val_met, bigru_hist = train_rnn(
    bigru_model, rnn_train, val, "M4_BiGRU",
)
print("validation:", bigru_val_met)
'''

COMPARE_VAL = r'''
# @title §6.2: Сравнение всех моделей на validation
all_val = baseline_val.copy()
all_val = pd.concat([
    all_val,
    pd.DataFrame([
        {"model": "M3_GRU", **gru_val_met},
        {"model": "M4_BiGRU", **bigru_val_met},
    ]),
], ignore_index=True).sort_values("mae")
display(all_val.round(4))
best_classic_name = baseline_val.loc[
    baseline_val["mae"].idxmin(), "model"
]
best_rnn_name = "M3_GRU" if gru_val_met["mae"] <= bigru_val_met["mae"] else "M4_BiGRU"
print("Лучший classic:", best_classic_name)
print("Лучший RNN:", best_rnn_name)
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(all_val["model"], all_val["mae"], color="steelblue")
ax.set_xlabel("MAE на validation")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
'''

TEST_EVAL = r'''
# @title §6.2: Оценка на test (один раз)
def predict_m0(name):
  return m0_results[name]["model"].predict(np.zeros((len(test), 1)))


def predict_m1():
  return m1_pipe.predict(test[TEXT_COL].astype(str))


def predict_m2():
  tp, tm, ridge = m2_bundle
  xt = tp.transform(test[TEXT_COL].astype(str))
  xm = tm.transform(meta_text(test))
  return ridge.predict(sparse.hstack([xt, xm]))


@torch.no_grad()
def predict_rnn(model):
  ds = SeqDataset(
      test[TEXT_COL].astype(str).tolist(),
      test[TARGET].to_numpy(dtype=float),
      vocab_rnn,
  )
  ld = DataLoader(ds, 64, False, collate_fn=collate_batch)
  model.eval()
  preds = []
  for tok, ln, _ in ld:
    tok, ln = tok.to(DEVICE), ln.to(DEVICE)
    preds.append(model(tok, ln).cpu().numpy() * y_std + y_mean)
  return np.concatenate(preds)

if best_classic_name.startswith("M0"):
    pred_c = predict_m0(best_classic_name)
elif best_classic_name.startswith("M1"):
    pred_c = predict_m1()
else:
    pred_c = predict_m2()
rnn_best = gru_model if best_rnn_name == "M3_GRU" else bigru_model
pred_r = predict_rnn(rnn_best)
test_c = reg_metrics(y_te, pred_c)
test_r = reg_metrics(y_te, pred_r)
test_table = pd.DataFrame([
    {"model": best_classic_name, **test_c},
    {"model": best_rnn_name, **test_r},
])
display(test_table.round(4))
'''

ERROR_ANALYSIS = r'''
# @title §6.2: Интерпретация ошибок (validation, лучший RNN)
va_ds = SeqDataset(
    val[TEXT_COL].astype(str).tolist(),
    val[TARGET].to_numpy(dtype=float),
    vocab_rnn,
)
va_ld = DataLoader(va_ds, 64, False, collate_fn=collate_batch)
rnn_best.eval()
vp = []
with torch.no_grad():
  for tok, ln, _ in va_ld:
    tok, ln = tok.to(DEVICE), ln.to(DEVICE)
    vp.append(rnn_best(tok, ln).cpu().numpy() * y_std + y_mean)
val_analysis = val.copy()
val_analysis["pred"] = np.concatenate(vp)
val_analysis["abs_err"] = (
    val_analysis["pred"] - val_analysis[TARGET]
).abs()
by_type = (
    val_analysis.groupby("type")["abs_err"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False)
    .head(8)
)
display(by_type.round(3))
worst = val_analysis.nlargest(5, "abs_err")[
    ["title", TARGET, "pred", "abs_err"]
]
display(worst.round(3))
'''

CONCLUSIONS_CODE = r'''
# @title §7.1: Итоговая таблица и выводы (числа)
summary_final = all_val.merge(
    test_table, on="model", how="left", suffixes=("_val", "_test"),
)
display(summary_final.round(4))
print("Seed:", SEED)
print("Устройство:", DEVICE)
'''