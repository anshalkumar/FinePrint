"""Compare two texts inside a web page, where Python runs in Pyodide and the network in JavaScript.

JavaScript can only run the network asynchronously, so a comparison has two steps: `prepare` says
which token ids the network has to read, and `finish` takes its answers and returns the report.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from fineprint.engine import Draft, find_edits
from fineprint.scorer import MODEL_FOLDER, Reader
from fineprint.wordpiece import WordPiece


class AnsweredReader(Reader):
    """Looks the network's answers up. Pairs without an answer score 0 and are kept in `asked`."""

    def __init__(self, folder: Path = MODEL_FOLDER) -> None:
        super().__init__(folder)
        self.answers: dict[tuple[str, str], float] = {}
        self.asked: list[tuple[str, str]] = []

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        self.asked += [pair for pair in pairs if pair not in self.answers]
        return np.array([self.answers.get(pair, 0.0) for pair in pairs], dtype=np.float32)


@lru_cache(maxsize=1)
def _reader() -> AnsweredReader:
    return AnsweredReader()


@lru_cache(maxsize=1)
def _tokenizer() -> WordPiece:
    stored = json.loads((MODEL_FOLDER / "tokenizer.json").read_text(encoding="utf-8"))
    return WordPiece(stored["model"]["vocab"], _reader().config["max_length"])


class Comparison:
    """One comparison, from the two texts to the report."""

    def __init__(self, old: str, new: str, doc_type: str = "") -> None:
        self.draft: Draft = find_edits(old, new, doc_type)
        self.pairs: list[tuple[str, str]] = []

    def prepare(self) -> str:
        """The network's inputs as JSON: a list of [token ids, type ids]."""
        reader = _reader()
        reader.answers, reader.asked = {}, []
        self.draft.report(reader)
        self.pairs = list(dict.fromkeys(reader.asked))
        return json.dumps([_tokenizer().encode(*pair) for pair in self.pairs])

    def finish(self, logits: Sequence[float]) -> str:
        """The report as JSON, given one logit for each input."""
        reader = _reader()
        scores = 1 / (1 + np.exp(-np.array(logits, dtype=np.float32)))
        reader.answers = dict(zip(self.pairs, scores.tolist(), strict=True))
        return json.dumps(self.draft.report(reader).as_dict())
