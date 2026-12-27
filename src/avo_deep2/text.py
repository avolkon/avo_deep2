"""Предобработка текстов, словарь и индексация."""


def tokenize(text: str) -> list[str]:
    """Нормализовать текст и разбить его на слова.

    Аргументы:
        text: исходный текст.

    Возвращает список токенов.
    """
    raise NotImplementedError


class Vocabulary:
    """Словарь, построенный только по обучающей выборке."""

    def fit(self, texts: list[str]) -> "Vocabulary":
        """Построить словарь по обучающим текстам.

        Аргументы:
            texts: тексты обучающей выборки.

        Возвращает этот же словарь.
        """
        raise NotImplementedError

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Преобразовать тексты в последовательности индексов.

        Аргументы:
            texts: исходные тексты.

        Возвращает списки индексов ограниченной длины.
        """
        raise NotImplementedError


def collate(sequences: list[list[int]]):
    """Дополнить последовательности до общей длины внутри пакета.

    Аргументы:
        sequences: списки индексов.

    Возвращает тензор индексов и длины последовательностей.
    """
    raise NotImplementedError
