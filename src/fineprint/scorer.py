"""Run the trained models with ONNX Runtime and numpy. No PyTorch needed."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from fineprint import tagger
from fineprint.ai_clauses import STATEMENTS, may_be_about_training, with_lead_in
from fineprint.encoding import EditText, encode_pair
from fineprint.outputs import AI, ALL, MATERIAL, topic_groups

MODEL_FOLDER = Path(__file__).parent / "model"


def _log_odds(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-4, 1 - 1e-4)
    return np.log(clipped / (1 - clipped))


class Reader:
    """Everything the package predicts about an edit.

    `scorer(edits)` returns {"material": array, "ai:permits": array, "topic:Courts": array, ...},
    with one probability per edit in each array. A subclass runs the network in `score_pairs`.
    """

    outputs = ALL

    def __init__(self, folder: Path = MODEL_FOLDER) -> None:
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.thresholds: dict[str, float] = self.config["thresholds"]
        self.taggers = tagger.load(folder / "tags.npz")

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """The probability that the second text says something that the first one does not."""
        raise NotImplementedError

    def read_ai(self, clauses: Sequence[str]) -> np.ndarray:
        """Which statements about AI training does each clause make? Shape (clauses, statements).

        The model and a linear model over words make different mistakes, so their log-odds are
        mixed. How much the model counts for each statement was chosen on the dev companies.
        """
        pairs = [(clause, statement) for clause in clauses for statement in STATEMENTS.values()]
        follows = 1 - self.score_pairs(pairs).reshape(-1, len(STATEMENTS))
        share = np.array([self.config["model_share"][name] for name in AI])
        mixed = share * _log_odds(follows) + (1 - share) * _log_odds(self.taggers["ai"](clauses))
        return 1 / (1 + np.exp(-mixed))

    def __call__(self, edits: Sequence[EditText]) -> dict[str, np.ndarray]:
        scores = {name: np.zeros(len(edits), dtype=np.float32) for name in self.outputs}
        scores[MATERIAL] = self.score_pairs([encode_pair(edit) for edit in edits])
        clauses = [with_lead_in(edit.new or edit.old, edit.lead_in) for edit in edits]

        rows = [
            row
            for row, edit in enumerate(edits)
            if may_be_about_training(edit.new or edit.old, edit.lead_in)
        ]
        if rows:
            found = self.read_ai([clauses[row] for row in rows])
            for column, name in enumerate(AI):
                scores[name][rows] = found[:, column]

        for group in ("terms", "privacy"):
            rows = [row for row, edit in enumerate(edits) if group in topic_groups(edit.doc_type)]
            if rows and group in self.taggers:
                found = self.taggers[group]([clauses[row] for row in rows])
                for column, name in enumerate(self.taggers[group].labels):
                    scores[name][rows] = found[:, column]
        return scores


class Network:
    """A BERT that gives one logit for a pair of texts, in ONNX Runtime."""

    def __init__(self, model: Path, tokenizer: Path, max_length: int, threads: int = 0) -> None:
        # Imported here because the web page has neither of them. See browser.py.
        import onnxruntime
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding(length=None)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, pairs: Sequence[tuple[str, str]], batch: int = 32) -> np.ndarray:
        logits = np.zeros(len(pairs), dtype=np.float32)
        order = sorted(range(len(pairs)), key=lambda index: sum(map(len, pairs[index])))
        for start in range(0, len(order), batch):
            chosen = order[start : start + batch]
            encoded = self.tokenizer.encode_batch([pairs[index] for index in chosen])
            inputs = {
                "input_ids": [item.ids for item in encoded],
                "attention_mask": [item.attention_mask for item in encoded],
                "token_type_ids": [item.type_ids for item in encoded],
            }
            inputs = {name: np.array(rows, dtype=np.int64) for name, rows in inputs.items()}
            logits[chosen] = self.session.run(["logits"], inputs)[0][:, 0]
        return logits


class Scorer(Reader):
    """Runs FinePrint's own network with ONNX Runtime."""

    def __init__(self, folder: Path = MODEL_FOLDER, threads: int = 0) -> None:
        if not (folder / "model.onnx").exists():
            raise FileNotFoundError(f"No model.onnx in {folder}. See docs/rebuild.md.")
        super().__init__(folder)
        self.network = Network(
            folder / "model.onnx", folder / "tokenizer.json", self.config["max_length"], threads
        )
        self.session = self.network.session

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch: int = 32) -> np.ndarray:
        """The probability that the second text says something that the first one does not."""
        return 1 / (1 + np.exp(-self.network(pairs, batch)))


@lru_cache(maxsize=1)
def default_scorer() -> Scorer:
    """Load the bundled model once per process."""
    return Scorer()
