"""Обучение рекуррентной сети и получение прогнозов."""

from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from avo_deep2 import config
from avo_deep2.evaluation import regression_metrics
from avo_deep2.text import collate


class SequenceDataset(Dataset):
    """Набор текстов и целевых рейтингов."""

    def __init__(
        self,
        texts: list[str],
        targets: np.ndarray,
        vocab,
        y_mean: float = 0.0,
        y_std: float = 1.0,
    ) -> None:
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.sequences = vocab.encode(texts)
        self.y_mean = y_mean
        self.y_std = y_std

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.targets[idx]


def _collate_batch(batch):
    seqs, targets = zip(*batch)
    tokens, lengths = collate(list(seqs))
    return tokens, lengths, torch.stack(targets)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loader(
    texts: list[str],
    targets: np.ndarray,
    vocab,
    batch_size: int,
    shuffle: bool,
    y_mean: float = 0.0,
    y_std: float = 1.0,
) -> DataLoader:
    """Собрать DataLoader с фиксированным seed воркеров."""
    ds = SequenceDataset(texts, targets, vocab, y_mean=y_mean, y_std=y_std)
    gen = torch.Generator()
    gen.manual_seed(config.SEED)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_batch,
        generator=gen,
    )


def train_model(
    model,
    train_loader,
    val_loader,
    cfg: dict | None = None,
) -> dict:
    """Обучить модель с ранней остановкой и лучшим чекпоинтом.

    Аргументы:
        model: нейронная сеть.
        train_loader: пакеты обучающей выборки.
        val_loader: пакеты валидационной выборки.
        config: параметры обучения.

    Возвращает историю обучения и лучшие метрики.
    """
    cfg = cfg or {}
    device = _device()
    model = model.to(device)
    lr = cfg.get("lr", config.LEARNING_RATE)
    max_epochs = cfg.get("max_epochs", config.MAX_EPOCHS)
    patience = cfg.get("patience", config.PATIENCE)
    y_mean = float(cfg["y_mean"])
    y_std = float(cfg["y_std"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    wait = 0
    history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_mse": []}

    for _epoch in range(max_epochs):
        model.train()
        losses = []
        for tokens, lengths, targets in train_loader:
            tokens = tokens.to(device)
            lengths = lengths.to(device)
            targets = (targets - y_mean) / y_std
            targets = targets.to(device)
            optimizer.zero_grad()
            pred = model(tokens, lengths)
            loss = criterion(pred, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        val_preds = []
        val_true = []
        val_losses = []
        with torch.no_grad():
            for tokens, lengths, targets in val_loader:
                tokens = tokens.to(device)
                lengths = lengths.to(device)
                scaled = (targets - y_mean) / y_std
                scaled = scaled.to(device)
                pred = model(tokens, lengths)
                val_losses.append(criterion(pred, scaled).item())
                val_preds.append(pred.cpu().numpy())
                val_true.append(targets.numpy())
        val_pred = np.concatenate(val_preds) if val_preds else np.array([])
        val_true_arr = np.concatenate(val_true) if val_true else np.array([])
        val_pred_orig = val_pred * y_std + y_mean
        metrics = regression_metrics(val_true_arr, val_pred_orig)
        val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(metrics["mae"])
        history["val_mse"].append(metrics["mse"])

        if metrics["mae"] < best_val_mae:
            best_val_mae = metrics["mae"]
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_val_mae": best_val_mae,
        "epochs_trained": len(history["train_loss"]),
        "device": str(device),
    }


def predict(model, loader) -> np.ndarray:
    """Получить прогнозы модели.

    Аргументы:
        model: обученная нейронная сеть.
        loader: пакеты данных.

    Возвращает массив прогнозов.
    """
    device = _device()
    model = model.to(device)
    model.eval()
    y_mean = float(getattr(loader.dataset, "y_mean", 0.0))
    y_std = float(getattr(loader.dataset, "y_std", 1.0))

    preds = []
    with torch.no_grad():
        for tokens, lengths, _targets in loader:
            tokens = tokens.to(device)
            lengths = lengths.to(device)
            out = model(tokens, lengths).cpu().numpy()
            preds.append(out)
    scaled = np.concatenate(preds) if preds else np.array([])
    return scaled * y_std + y_mean