"""Рекуррентная нейронная сеть на PyTorch."""

from torch import nn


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
        raise NotImplementedError

    def forward(self, tokens, lengths):
        """Вычислить прогноз рейтинга.

        Аргументы:
            tokens: тензор индексов.
            lengths: длины последовательностей.

        Возвращает тензор прогнозов.
        """
        raise NotImplementedError
