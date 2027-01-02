"""Рекуррентная нейронная сеть на PyTorch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from avo_deep2 import config


class RecurrentRegressor(nn.Module):
    """Регрессия рейтинга: обучаемые эмбеддинги и GRU."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ) -> None:
        """Создать слои модели.

        Аргументы:
            vocab_size: размер словаря.
            embedding_dim: размерность эмбеддингов.
            hidden_dim: размер скрытого состояния GRU.
            dropout: вероятность dropout.
            bidirectional: использовать ли двунаправленную GRU.
        """
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=config.PAD_ID,
        )
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, 1)

    def forward(self, tokens, lengths):
        """Вычислить прогноз рейтинга.

        Аргументы:
            tokens: тензор индексов.
            lengths: длины последовательностей.

        Возвращает тензор прогнозов.
        """
        emb = self.embedding(tokens)
        lengths_cpu = lengths.clamp(min=1).cpu()
        packed = pack_padded_sequence(
            emb,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)
        idx = torch.arange(out.size(1), device=out.device).unsqueeze(0)
        mask = idx < lengths.unsqueeze(1).to(out.device)
        masked = out * mask.unsqueeze(-1).float()
        pooled = masked.sum(dim=1) / lengths.clamp(min=1).unsqueeze(
            1
        ).float().to(out.device)
        pooled = self.dropout(pooled)
        return self.head(pooled).squeeze(1)