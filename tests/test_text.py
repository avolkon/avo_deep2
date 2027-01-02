"""Тесты токенизации и словаря."""

from avo_deep2 import config
from avo_deep2.text import Vocabulary, collate, tokenize


def test_tokenize_russian():
    tokens = tokenize("Фильм 2020 года — драма!")
    assert "фильм" in tokens
    assert "драма" in tokens


def test_vocab_unk_and_pad():
    vocab = Vocabulary().fit(["один два три", "два три четыре"])
    enc = vocab.encode(["пять шесть"])
    assert enc[0][0] == config.UNK_ID
    batch, lengths = collate(enc)
    assert int(lengths[0]) == len(enc[0])