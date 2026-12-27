# Фрагмент для вставки в ноутбук (импорты — в ячейке §1.1).

DATA_FILE = "films_data.csv"
COLUMNS = (
    "title", "type", "genre", "imdb_rating", "summary", "plot",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_data_path():
    root = Path("/kaggle/input")
    if root.is_dir():
        found = list(root.rglob(DATA_FILE))
        if len(found) == 1:
            return found[0]
        pref = [p for p in found if "movie-plots" in str(p)]
        if len(pref) == 1:
            return pref[0]
    cache = Path(tempfile.gettempdir()) / "avo_deep2_cache" / DATA_FILE
    if cache.is_file() and cache.stat().st_size > 1_000_000:
        return cache
    token = os.environ.get(KAGGLE_TOKEN_NAME, "").strip()
    if not token:
        raise RuntimeError(
            "Подключите датасет Kaggle или задайте "
            f"секрет {KAGGLE_TOKEN_NAME}"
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
    return cache


path = resolve_data_path()
df_raw = pd.read_csv(path)
print(path, len(df_raw), sha256_file(path))

WORD_RE = re.compile(r"[\w\d]+", flags=re.UNICODE)


def tokenize(text):
    norm = unicodedata.normalize("NFKC", str(text or "")).lower()
    return WORD_RE.findall(norm)


clean = df_raw.copy()
clean["imdb_rating"] = pd.to_numeric(clean["imdb_rating"], errors="coerce")
clean = clean[clean["imdb_rating"].notna() & np.isfinite(clean["imdb_rating"])]
clean = clean[clean["plot"].notna() & (clean["plot"].astype(str).str.strip() != "")]
clean = clean[clean["plot"].map(lambda x: len(tokenize(x)) > 0)]
clean = clean.drop_duplicates().reset_index(drop=True)
print("после очистки", len(clean))
display(clean.describe(include="all").transpose().head(10))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
clean["imdb_rating"].hist(bins=30, ax=ax[0])
clean["plot"].map(lambda t: len(tokenize(t))).hist(bins=30, ax=ax[1])
plt.show()


def norm_key(v):
    t = str(v or "").strip().lower()
    return re.sub(r"\s+", " ", t)


def group_split(frame):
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
        pk = norm_key(row["plot"])
        if pk:
            pmap.setdefault(pk, i)
            union(i, pmap[pk])
        tk = norm_key(row["title"])
        if tk:
            tmap.setdefault(tk, i)
            union(i, tmap[tk])
    groups = np.array([find(i) for i in range(n)])
    idx = np.arange(n)
    gss = GroupShuffleSplit(1, test_size=0.15, random_state=SEED)
    tr_val, te = next(gss.split(idx, groups=groups))
    rel = 0.15 / 0.85
    tr, va = next(
        GroupShuffleSplit(1, test_size=rel, random_state=SEED).split(
            tr_val, groups=groups[tr_val],
        )
    )
    train = frame.iloc[tr_val[tr]].reset_index(drop=True)
    val = frame.iloc[tr_val[va]].reset_index(drop=True)
    test = frame.iloc[te].reset_index(drop=True)
    return train, val, test


train, val, test = group_split(clean)
print("train/val/test", len(train), len(val), len(test))

y_tr = train[TARGET].to_numpy(float)
y_va = val[TARGET].to_numpy(float)
y_te = test[TARGET].to_numpy(float)


def metrics(y, pred):
    return {
        "mae": mean_absolute_error(y, pred),
        "mse": mean_squared_error(y, pred),
    }


rows = []
for name, strat in (("M0_mean", "mean"), ("M0_median", "median")):
    m = DummyRegressor(strategy=strat)
    m.fit(np.zeros((len(train), 1)), y_tr)
    rows.append({"model": name, **metrics(y_va, m.predict(np.zeros((len(val), 1))))})

best_m1 = None
for alpha in (0.1, 1.0, 10.0):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            min_df=2, max_features=100000, ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("ridge", Ridge(alpha=alpha, random_state=SEED)),
    ])
    pipe.fit(train[TEXT_COLUMN].astype(str), y_tr)
    pred = pipe.predict(val[TEXT_COLUMN].astype(str))
    row = {"model": f"M1_a{alpha}", **metrics(y_va, pred)}
    rows.append(row)
    if not best_m1 or row["mae"] < best_m1["mae"]:
        best_m1 = row
        m1_model = pipe

meta_tr = (
    train["type"].fillna("").astype(str)
    + " "
    + train["genre"].fillna("").astype(str)
)
meta_va = (
    val["type"].fillna("").astype(str) + " " + val["genre"].fillna("").astype(str)
)
tfidf_p = TfidfVectorizer(
    min_df=2, max_features=100000, ngram_range=(1, 2), sublinear_tf=True,
)
tfidf_m = TfidfVectorizer(
    min_df=2, max_features=10000, ngram_range=(1, 2), sublinear_tf=True,
)
xtr = tfidf_p.fit_transform(train[TEXT_COLUMN].astype(str))
xva = tfidf_p.transform(val[TEXT_COLUMN].astype(str))
mtr = tfidf_m.fit_transform(meta_tr)
mva = tfidf_m.transform(meta_va)
xtr2 = sparse.hstack([xtr, mtr])
xva2 = sparse.hstack([xva, mva])
best_m2, m2 = None, None
for alpha in (0.1, 1.0, 10.0):
    r = Ridge(alpha=alpha, random_state=SEED)
    r.fit(xtr2, y_tr)
    pred = r.predict(xva2)
    row = {"model": f"M2_a{alpha}", **metrics(y_va, pred)}
    rows.append(row)
    if not best_m2 or row["mae"] < best_m2["mae"]:
        best_m2 = row
        m2 = (tfidf_p, tfidf_m, r)

val_df = pd.DataFrame(rows).sort_values("mae")
display(val_df)


class Vocab:
    def __init__(self):
        self.w2i = {}
        self.PAD, self.UNK = 0, 1

    @property
    def size(self):
        return len(self.w2i) + 2

    def fit(self, texts):
        freq = {}
        for text in texts:
            for tok in tokenize(text):
                freq[tok] = freq.get(tok, 0) + 1
        items = sorted(
            [(w, c) for w, c in freq.items() if c >= 2],
            key=lambda x: (-x[1], x[0]),
        )[:30000]
        self.w2i = {w: i + 2 for i, (w, _) in enumerate(items)}
        return self

    def encode(self, texts, max_len=256):
        out = []
        for text in texts:
            ids = [self.w2i.get(t, self.UNK) for t in tokenize(text)][:max_len]
            out.append(ids)
        return out


class SeqDS(Dataset):
    def __init__(self, texts, y, vocab, y_mean, y_std):
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq = vocab.encode(texts)
        self.y_mean, self.y_std = y_mean, y_std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.seq[i], self.y[i]


class RNNReg(nn.Module):
    def __init__(self, vocab_size, bi=False):
        super().__init__()
        self.bi = bi
        self.emb = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=bi)
        out = 256 if bi else 128
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(out, 1)

    def forward(self, tok, lengths):
        emb = self.emb(tok)
        packed = pack_padded_sequence(
            emb, lengths.clamp(min=1).cpu(),
            batch_first=True, enforce_sorted=False,
        )
        _, h = self.gru(packed)
        h = torch.cat([h[-2], h[-1]], dim=1) if self.bi else h[-1]
        return self.head(self.drop(h)).squeeze(1)


def collate_batch(batch):
    seqs, ys = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    mlen = int(lengths.max()) if seqs else 0
    tok = torch.full((len(seqs), mlen), 0, dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            tok[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return tok, lengths, torch.stack(ys)


rnn_train = train
if not torch.cuda.is_available():
    n = max(500, int(0.1 * len(train)))
    rnn_train = train.sample(n=n, random_state=SEED).reset_index(drop=True)
    print("CPU: подвыборка train для RNN", len(rnn_train))

vocab = Vocab().fit(rnn_train[TEXT_COLUMN].astype(str).tolist())
y_mean = float(rnn_train[TARGET].mean())
y_std = float(rnn_train[TARGET].std()) or 1.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rnn_rows = []
models = {}


def train_rnn(label, bi):
    m = RNNReg(vocab.size, bi).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    y_sub = rnn_train[TARGET].to_numpy(float)
    tr_ds = SeqDS(
        rnn_train[TEXT_COLUMN].astype(str).tolist(), y_sub,
        vocab, y_mean, y_std,
    )
    va_ds = SeqDS(
        val[TEXT_COLUMN].astype(str).tolist(), y_va, vocab, y_mean, y_std,
    )
    tr_ld = DataLoader(tr_ds, 64, True, collate_fn=collate_batch)
    va_ld = DataLoader(va_ds, 64, False, collate_fn=collate_batch)
    best_mae, best_state, wait = 1e9, None, 0
    hist = []
    for epoch in range(8):
        m.train()
        losses = []
        for tok, ln, yb in tr_ld:
            tok, ln = tok.to(device), ln.to(device)
            ys = ((yb - y_mean) / y_std).to(device)
            opt.zero_grad()
            loss = crit(m(tok, ln), ys)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        m.eval()
        preds, true = [], []
        with torch.no_grad():
            for tok, ln, yb in va_ld:
                tok, ln = tok.to(device), ln.to(device)
                out = m(tok, ln).cpu().numpy() * y_std + y_mean
                preds.append(out)
                true.append(yb.numpy())
        pred = np.concatenate(preds)
        true_a = np.concatenate(true)
        met = metrics(true_a, pred)
        hist.append({"epoch": epoch + 1, "train_loss": np.mean(losses), **met})
        if met["mae"] < best_mae:
            best_mae = met["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 2:
                break
    m.load_state_dict(best_state)
    display(pd.DataFrame(hist))
    return m, met


for bi, name in ((False, "M3_gru"), (True, "M4_bigru")):
    model, met = train_rnn(name, bi)
    models[name] = model
    rnn_rows.append({"model": name, **met})

rnn_val = pd.DataFrame(rnn_rows).sort_values("mae")
display(rnn_val)

best_c = val_df.loc[val_df["mae"].idxmin(), "model"]
if str(best_c).startswith("M1"):
    best_c = "M1_tfidf_plot"
if str(best_c).startswith("M2"):
    best_c = "M2_tfidf_extra"
best_r = rnn_val.loc[rnn_val["mae"].idxmin(), "model"]

if best_c == "M1_tfidf_plot":
    pred_te = m1_model.predict(test[TEXT_COLUMN].astype(str))
elif best_c == "M2_tfidf_extra":
    tp, tm, r = m2
    xt = sparse.hstack([
        tp.transform(test[TEXT_COLUMN].astype(str)),
        tm.transform(
            test["type"].fillna("").astype(str)
            + " "
            + test["genre"].fillna("").astype(str)
        ),
    ])
    pred_te = r.predict(xt)
else:
    m0 = DummyRegressor(strategy="mean")
    m0.fit(np.zeros((len(train), 1)), y_tr)
    pred_te = m0.predict(np.zeros((len(test), 1)))

te_ds = SeqDS(
    test[TEXT_COLUMN].astype(str).tolist(), y_te, vocab, y_mean, y_std,
)
te_ld = DataLoader(te_ds, 64, False, collate_fn=collate_batch)
preds = []
models[best_r].eval()
with torch.no_grad():
    for tok, ln, _ in te_ld:
        tok, ln = tok.to(device), ln.to(device)
        preds.append(
            models[best_r](tok, ln).cpu().numpy() * y_std + y_mean
        )
pred_r = np.concatenate(preds)
print("test classic", metrics(y_te, pred_te))
print("test rnn", metrics(y_te, pred_r))

work = val.copy()
model_best = models[best_r]
va_ds = SeqDS(val[TEXT_COLUMN].astype(str).tolist(), y_va, vocab, y_mean, y_std)
va_ld = DataLoader(va_ds, 64, False, collate_fn=collate_batch)
vp = []
model_best.eval()
with torch.no_grad():
    for tok, ln, _ in va_ld:
        tok, ln = tok.to(device), ln.to(device)
        vp.append(model_best(tok, ln).cpu().numpy() * y_std + y_mean)
work["y_pred"] = np.concatenate(vp)
work["abs_err"] = (work["y_pred"] - work["imdb_rating"]).abs()
display(work.groupby("type")["abs_err"].mean().sort_values(ascending=False))
display(work.nlargest(5, "abs_err")[["title", "imdb_rating", "y_pred"]])