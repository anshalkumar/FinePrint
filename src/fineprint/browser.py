"""Run FinePrint inside a web page, where Python runs in Pyodide and the networks in JavaScript.

JavaScript can only run a network asynchronously. A comparison therefore has two steps: `prepare`
says which token ids the network has to read, and `finish` takes its answers and returns the report.
Questions about a document can need several rounds, so `Desk` repeats its work until no answer of a
network is missing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from fineprint.answers import answer
from fineprint.engine import Draft, find_edits
from fineprint.matters import ai_judge, find_matters
from fineprint.retrieval import Library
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


class Desk:
    """A company's documents, open for questions.

    `step` returns JSON: either {"result": ...} or {"network": name, "inputs": [...]}. In the second
    case the page runs that network, hands the logits to `tell`, and calls `step` again.
    """

    def __init__(self, documents: str) -> None:
        """`documents` is a JSON list of [document type, text]."""
        self.library = Library([(kind, text) for kind, text in json.loads(documents)])
        self.question: str | None = None
        self.ranks: dict[tuple[str, str], float] = {}
        self.missing: list[tuple[str, str]] = []
        self.pairs: list[tuple[str, str]] = []

    def ask(self, question: str | None) -> None:
        """Start on a question, or with None on the list of what matters."""
        self.question = question

    def _rank(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        self.missing += [pair for pair in pairs if pair not in self.ranks]
        return np.array([self.ranks.get(pair, 0.0) for pair in pairs], dtype=np.float32)

    def step(self) -> str:
        reader = _reader()
        reader.asked, self.missing = [], []
        if self.question is None:
            found = find_matters(self.library, self._rank, ai_judge(reader))
            result = [finding.as_dict() for finding in found]
        else:
            result = answer(self.library, self.question, self._rank, ai_judge(reader)).as_dict()
        # What the judge says decides what is ranked, so its network goes first.
        name, asked = ("edits", reader.asked) if reader.asked else ("answers", self.missing)
        if not asked:
            return json.dumps({"result": result, "clauses": len(self.library.passages)})
        self.pairs = list(dict.fromkeys(asked))
        inputs = [_tokenizer().encode(*pair) for pair in self.pairs]
        return json.dumps({"network": name, "inputs": inputs})

    def tell(self, network: str, logits: Sequence[float]) -> None:
        values = np.array(logits, dtype=np.float32)
        if network == "edits":
            values = 1 / (1 + np.exp(-values))
        known = _reader().answers if network == "edits" else self.ranks
        known.update(zip(self.pairs, values.tolist(), strict=True))
