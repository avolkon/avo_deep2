"""Предобработка текстов, словарь и индексация."""

from __future__ import annotations

import re
import unicodedata

import torch

from avo_deep2 import config

_WORD_RE = re.compile(r"[\w\d]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Нормализовать текст и разбить его на слова.

    Аргументы:
        text: исходный текст.

    Возвращает список токенов.
    """
    if text is None:
        return []
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    return _WORD_RE.findall(norm)


class Vocabulary:
    """Словарь, построенный только по обучающей выборке."""

    def __init__(self) -> None:
        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.fitted = False

    def fit(self, texts: list[str]) -> "Vocabulary":
        """Построить словарь по обучающим текстам.

        Аргументы:
            texts: тексты обучающей выборки.

        Возвращает этот же словарь.
        """
        freq: dict[str, int] = {}
        for text in texts:
            for tok in tokenize(text):
                freq[tok] = freq.get(tok, 0) + 1
        items = [
            (w, c) for w, c in freq.items() if c >= config.MIN_FREQ
        ]
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[: config.VOCAB_SIZE]
        self.word2idx = {w: i + 2 for i, (w, _) in enumerate(items)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.idx2word[config.PAD_ID] = "<PAD>"
        self.idx2word[config.UNK_ID] = "<UNK>"
        self.fitted = True
        return self

    @property
    def size(self) -> int:
        """Размер словаря с PAD и UNK."""
        return len(self.word2idx) + 2

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Преобразовать тексты в последовательности индексов.

        Аргументы:
            texts: исходные тексты.

        Возвращает списки индексов ограниченной длины.
        """
        if not self.fitted:
            raise RuntimeError("Словарь не построен: вызовите fit")
        encoded: list[list[int]] = []
        for text in texts:
            tokens = tokenize(text)
            ids = [
                self.word2idx.get(t, config.UNK_ID) for t in tokens
            ][: config.MAX_LEN]
            encoded.append(ids)
        return encoded


def collate(sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Дополнить последовательности до общей длины внутри пакета.

    Аргументы:
        sequences: списки индексов.

    Возвращает тензор индексов и длины последовательностей.
    """
    lengths = torch.tensor(
        [len(s) for s in sequences],
        dtype=torch.long,
    )
    max_len = int(lengths.max().item()) if len(sequences) else 0
    batch = torch.full(
        (len(sequences), max_len),
        config.PAD_ID,
        dtype=torch.long,
    )
    for i, seq in enumerate(sequences):
        if seq:
            batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return batch, lengths