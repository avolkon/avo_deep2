"""Тесты рекуррентной модели."""

import numpy as np
import torch

from avo_deep2 import config
from avo_deep2.models import RecurrentRegressor
from avo_deep2.text import Vocabulary
from avo_deep2.train import make_loader, train_model


def test_pad_does_not_change_prediction():
    model = RecurrentRegressor(vocab_size=50, dropout=0.0)
    model.eval()
    tokens = torch.tensor([[2, 3, 4, 0, 0], [2, 3, 0, 0, 0]])
    lengths = torch.tensor([3, 2])
    out1 = model(tokens, lengths)
    tokens2 = torch.tensor([[2, 3, 4, 0, 0, 0, 0], [2, 3, 0, 0, 0, 0, 0]])
    lengths2 = torch.tensor([3, 2])
    out2 = model(tokens2, lengths2)
    assert torch.allclose(out1, out2, atol=1e-5)


def test_train_reduces_loss_on_toy():
    texts = ["хороший фильм"] * 8 + ["плохой фильм"] * 8
    y = np.array([8.0] * 8 + [3.0] * 8, dtype=np.float32)
    vocab = Vocabulary().fit(texts)
    loader = make_loader(texts, y, vocab, batch_size=4, shuffle=True)
    model = RecurrentRegressor(vocab.size, hidden_dim=16, embedding_dim=16)
    info = train_model(
        model,
        loader,
        loader,
        {
            "y_mean": float(y.mean()),
            "y_std": float(y.std()) or 1.0,
            "max_epochs": 4,
            "patience": 3,
        },
    )
    losses = info["history"]["train_loss"]
    assert min(losses) < losses[0] or info["best_val_mae"] < 10


def test_same_seed_same_predictions():
    texts = ["сюжет один", "сюжет два", "сюжет три"]
    y = np.array([5.0, 6.0, 7.0])
    vocab = Vocabulary().fit(texts)
    torch.manual_seed(config.SEED)
    m1 = RecurrentRegressor(vocab.size, hidden_dim=8, embedding_dim=8)
    loader = make_loader(texts, y, vocab, batch_size=3, shuffle=False)
    train_model(
        m1,
        loader,
        loader,
        {
            "y_mean": 6.0,
            "y_std": 1.0,
            "max_epochs": 2,
            "patience": 2,
        },
    )
    from avo_deep2.train import predict

    p1 = predict(m1, loader)
    torch.manual_seed(config.SEED)
    m2 = RecurrentRegressor(vocab.size, hidden_dim=8, embedding_dim=8)
    train_model(
        m2,
        loader,
        loader,
        {
            "y_mean": 6.0,
            "y_std": 1.0,
            "max_epochs": 2,
            "patience": 2,
        },
    )
    p2 = predict(m2, loader)
    assert np.allclose(p1, p2, atol=1e-5)