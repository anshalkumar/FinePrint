"""Eight simple ways to score an edit, so that the model has something to beat.

Every method gives one number per edit: higher should mean "more likely to change the meaning".
Added and removed clauses have no partner to compare with, so methods that measure the distance
between old and new give them the highest score.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fineprint.diffing import word_diff
from fineprint.evaluation import average_precision
from fineprint.segment import canonical

EMBEDDERS = ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5")
NLI_MODELS = ("cross-encoder/nli-deberta-v3-xsmall", "cross-encoder/nli-deberta-v3-small")

LEGAL_WORDS = re.compile(
    r"\b(not|no|never|without|unless|except|may|must|shall|will|can|cannot|rights?|require[sd]?|"
    r"consent|liab\w+|arbitrat\w+|fees?|refund\w*|terminat\w+|suspend\w*|retain\w*|collect\w*|"
    r"share\w*|disclos\w+|sell|sold|third|partners?|days?|months?|years?|\d+)\b",
    re.I,
)


def edit_distance(edits: pd.DataFrame) -> np.ndarray:
    pairs = zip(edits.old, edits.new, strict=True)
    ratio = [fuzz.ratio(canonical(old), canonical(new)) / 100 for old, new in pairs]
    return 1 - np.array(ratio)


def length(edits: pd.DataFrame) -> np.ndarray:
    return (edits.old.str.len() + edits.new.str.len()).to_numpy(dtype=float)


def legal_words(edits: pd.DataFrame) -> np.ndarray:
    """Density of legally loaded words among the words that changed."""
    scores = []
    for old, new in zip(edits.old, edits.new, strict=True):
        changed = " ".join(span.text for span in word_diff(old, new) if span.op != "same")
        scores.append(len(LEGAL_WORDS.findall(changed)) / (1 + 0.05 * len(changed.split())))
    return np.array(scores)


def embedding_distance(edits: pd.DataFrame, name: str) -> np.ndarray:
    model = SentenceTransformer(name)
    old = model.encode(edits.old.tolist(), normalize_embeddings=True)
    new = model.encode(edits.new.tolist(), normalize_embeddings=True)
    whole = (edits.old != "") & (edits.new != "")
    return np.where(whole, 1 - (old * new).sum(1), 1.0)


@torch.no_grad()
def not_equivalent(edits: pd.DataFrame, name: str, batch: int = 32) -> np.ndarray:
    """1 - min(P(old entails new), P(new entails old)), from a natural language inference model."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32).eval()
    entailment = next(k for k, v in model.config.id2label.items() if v.lower() == "entailment")

    def entails(premises: list[str], claims: list[str]) -> np.ndarray:
        parts = []
        for start in range(0, len(premises), batch):
            chosen = slice(start, start + batch)
            inputs = tokenizer(
                premises[chosen],
                claims[chosen],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            parts.append(model(**inputs).logits.softmax(-1)[:, entailment])
        return torch.cat(parts).numpy()

    whole = ((edits.old != "") & (edits.new != "")).to_numpy()
    old, new = edits.old[whole].tolist(), edits.new[whole].tolist()
    scores = np.ones(len(edits))
    scores[whole] = 1 - np.minimum(entails(old, new), entails(new, old))
    return scores


def bag_of_changes(old: str, new: str) -> str:
    """Words of the edit, prefixed by whether they were deleted or inserted."""
    if old and new:
        words = [
            f"{span.op}_{word.lower()}"
            for span in word_diff(old, new)
            if span.op != "same"
            for word in re.findall(r"\w+", span.text)
        ]
        return " ".join([*words, "kind_modified"])
    kind = "kind_added" if new else "kind_removed"
    return " ".join([*re.findall(r"\w+", (old + new).lower()), kind])


def bags(edits: pd.DataFrame) -> list[str]:
    return [bag_of_changes(old, new) for old, new in zip(edits.old, edits.new, strict=True)]


def tfidf_model(strength: float) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+"),
        LogisticRegression(alpha=1 / strength, max_iter=2000),
    )


def fit_tfidf(edits: pd.DataFrame) -> Pipeline:
    """Fit on the training split and choose the regularisation on the dev split."""
    train, dev = edits[edits.split == "train"], edits[edits.split == "dev"]
    best, best_score = None, -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for strength in (1.0, 3.0, 10.0, 30.0):
            model = tfidf_model(strength).fit(bags(train), train.material)
            score = average_precision(dev.material.to_numpy(), model.predict_proba(bags(dev))[:, 1])
            if score > best_score:
                best, best_score = model, score
    return best


def all_scores(edits: pd.DataFrame, tfidf: Pipeline) -> pd.DataFrame:
    scores = {
        "Edit distance": edit_distance(edits),
        "Length of the clause": length(edits),
        "Legal keywords": legal_words(edits),
    }
    for name in EMBEDDERS:
        scores[f"Embeddings, {name.split('/')[1]}"] = embedding_distance(edits, name)
    for name in NLI_MODELS:
        scores[f"Entailment, {name.split('/')[1]}"] = not_equivalent(edits, name)
    scores["TF-IDF + logistic regression"] = tfidf.predict_proba(bags(edits))[:, 1]
    return pd.DataFrame(scores, index=edits.index)
