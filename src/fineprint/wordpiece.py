"""BERT's tokenizer in plain Python, for the web page.

It gives the same ids as the `tokenizers` package, which has no build for the browser. The normal
package does not use this file.
"""

from __future__ import annotations

import unicodedata


def _is_control(char: str) -> bool:
    return char not in "\t\n\r" and unicodedata.category(char).startswith("C")


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    ascii_sign = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
    return ascii_sign or unicodedata.category(char).startswith("P")


def _is_chinese(char: str) -> bool:
    code = ord(char)
    return code >= 0x3400 and any(
        first <= code <= last
        for first, last in (
            (0x4E00, 0x9FFF),
            (0x3400, 0x4DBF),
            (0x20000, 0x2A6DF),
            (0x2A700, 0x2B73F),
            (0x2B740, 0x2B81F),
            (0x2B920, 0x2CEAF),
            (0xF900, 0xFAFF),
            (0x2F800, 0x2FA1F),
        )
    )


class WordPiece:
    """`WordPiece(vocabulary).encode(first, second)` returns token ids and type ids."""

    def __init__(self, vocabulary: dict[str, int], max_length: int = 256) -> None:
        self.vocabulary = vocabulary
        self.max_length = max_length
        self._cache: dict[str, list[int]] = {}

    @staticmethod
    def words(text: str) -> list[str]:
        cleaned = []
        for char in text:
            if char in "\0\ufffd" or _is_control(char):
                continue
            cleaned.append(f" {char} " if _is_chinese(char) else " " if char.isspace() else char)
        plain = unicodedata.normalize("NFD", "".join(cleaned))
        plain = "".join(char for char in plain if unicodedata.category(char) != "Mn")
        # One character at a time, because str.lower() changes a Greek sigma at the end of a word.
        plain = "".join(char.lower() for char in plain)
        return "".join(f" {char} " if _is_punctuation(char) else char for char in plain).split()

    def _pieces(self, word: str) -> list[int]:
        unknown = [self.vocabulary["[UNK]"]]
        if len(word) > 100:
            return unknown
        ids, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = word[start:end] if start == 0 else f"##{word[start:end]}"
                if piece in self.vocabulary:
                    ids.append(self.vocabulary[piece])
                    start = end
                    break
            else:
                return unknown
        return ids

    def ids(self, text: str) -> list[int]:
        found = []
        for word in self.words(text):
            if word not in self._cache:
                self._cache[word] = self._pieces(word)
            found += self._cache[word]
        return found

    def encode(self, first: str, second: str) -> tuple[list[int], list[int]]:
        """[CLS] first [SEP] second [SEP], with the longer text cut first if it is too long."""
        a, b = self.ids(first), self.ids(second)
        room = self.max_length - 3
        if len(a) + len(b) > room:
            short = min(len(a), len(b))
            long = max(short, room - short)
            if short + long > room:
                short, long = room // 2, room // 2 + room % 2
            keep = (short, long) if len(a) <= len(b) else (long, short)
            a, b = a[: keep[0]], b[: keep[1]]
        start, end = self.vocabulary["[CLS]"], self.vocabulary["[SEP]"]
        return [start, *a, end, *b, end], [0] * (len(a) + 2) + [1] * (len(b) + 1)
