"""Say what kind of clause a text is: arbitration, data retention, limits on liability and so on.

Clause types are mostly a matter of vocabulary, so a linear model over words and word pairs does the
job. It is stored in one small file, and running it takes nothing but numpy.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

_WORD = re.compile(r"[a-z][a-z'’]+")


def terms(text: str) -> list[str]:
    """Lower-case words, and pairs of neighbouring words."""
    words = _WORD.findall(text.lower())
    return words + [f"{first} {second}" for first, second in pairwise(words)]


@dataclass(slots=True)
class Tagger:
    """TF-IDF features and one logistic regression per label.

    `tagger(texts)` returns probabilities with shape (texts, labels).
    """

    labels: tuple[str, ...]
    vocabulary: list[str]
    idf: np.ndarray  # one value per term
    weights: np.ndarray  # terms x labels
    bias: np.ndarray  # one value per label
    _place: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._place = {term: place for place, term in enumerate(self.vocabulary)}

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        logits = np.tile(self.bias, (len(texts), 1)).astype(np.float32)
        for row, text in enumerate(texts):
            counts = Counter(self._place[term] for term in terms(text) if term in self._place)
            if counts:
                places = list(counts)
                values = (1 + np.log(list(counts.values()))) * self.idf[places]
                logits[row] += values @ self.weights[places] / np.linalg.norm(values)
        return 1 / (1 + np.exp(-logits))


def save(path: Path, taggers: dict[str, Tagger]) -> None:
    """Store named taggers in one compressed file."""
    arrays = {}
    for name, tagger in taggers.items():
        arrays[f"{name}.labels"] = np.array(tagger.labels)
        # One long byte string compresses far better than an array of strings.
        joined = "\n".join(tagger.vocabulary).encode("utf-8")
        arrays[f"{name}.vocabulary"] = np.frombuffer(joined, dtype=np.uint8)
        arrays[f"{name}.idf"] = tagger.idf.astype(np.float16)
        arrays[f"{name}.weights"] = tagger.weights.astype(np.float16)
        arrays[f"{name}.bias"] = tagger.bias.astype(np.float32)
    np.savez_compressed(path, **arrays)


def load(path: Path) -> dict[str, Tagger]:
    with np.load(path) as stored:
        names = dict.fromkeys(key.split(".")[0] for key in stored.files)
        return {
            name: Tagger(
                labels=tuple(stored[f"{name}.labels"].tolist()),
                vocabulary=stored[f"{name}.vocabulary"].tobytes().decode("utf-8").split("\n"),
                idf=stored[f"{name}.idf"].astype(np.float32),
                weights=stored[f"{name}.weights"].astype(np.float32),
                bias=stored[f"{name}.bias"],
            )
            for name in names
        }


def fit(
    texts: Sequence[str],
    targets: np.ndarray,
    labels: Sequence[str],
    strength: float = 30,
    seen_in: int = 2,
) -> Tagger:
    """Train on texts and a yes/no matrix with shape (texts, labels)."""
    # scikit-learn is only needed for training, so the package does not depend on it.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True, min_df=seen_in)
    features = vectorizer.fit_transform(texts)
    models = [
        LogisticRegression(alpha=1 / strength, max_iter=2000, class_weight="balanced").fit(
            features, column
        )
        for column in targets.T
    ]
    return Tagger(
        labels=tuple(labels),
        vocabulary=vectorizer.get_feature_names_out().tolist(),
        idf=vectorizer.idf_,
        weights=np.stack([model.coef_[0] for model in models], axis=1),
        bias=np.array([model.intercept_[0] for model in models]),
    )
