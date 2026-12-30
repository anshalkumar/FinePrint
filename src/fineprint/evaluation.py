"""Metrics with confidence intervals for small test sets."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve. Ties are scored at their average order."""
    order = np.argsort(-scores, kind="stable")
    ranked, values = labels[order], scores[order]
    true = np.cumsum(ranked)
    last_of_tie = np.append(np.diff(values) != 0, True)
    precision = (true / np.arange(1, len(ranked) + 1))[last_of_tie]
    recall = (true / max(true[-1], 1))[last_of_tie]
    return float(np.sum(np.diff(np.append(0.0, recall)) * precision))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Chance that a random positive outranks a random negative."""
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    wins = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(wins + ties / 2)


def f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    true = float(np.sum((labels == 1) & (predicted == 1)))
    return 2 * true / max(float(labels.sum() + predicted.sum()), 1.0)


def macro_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    return (f1(labels, predicted) + f1(1 - labels, 1 - predicted)) / 2


def best_threshold(labels: np.ndarray, scores: np.ndarray, metric: Metric = macro_f1) -> float:
    """Pick the cut-off that maximises a metric. Use on development data only."""
    values = np.unique(scores)
    cuts = np.concatenate([[values[0] - 1e-9], (values[1:] + values[:-1]) / 2])
    results = [metric(labels, (scores > cut).astype(int)) for cut in cuts]
    return float(cuts[int(np.argmax(results))])


def cut_for_recall(labels: np.ndarray, scores: np.ndarray, recall: float = 0.9) -> float:
    """The highest cut-off that keeps `recall` of the positives. Use on development data only."""
    kept = np.sort(scores[labels == 1])[::-1]
    return float(kept[int(np.ceil(recall * len(kept) - 1e-9)) - 1])


def load_at_recall(labels: np.ndarray, scores: np.ndarray, recall: float = 0.9) -> float:
    """Share of items a reader must open, best first, to see `recall` of the positives."""
    order = np.argsort(-scores, kind="stable")
    found = np.cumsum(labels[order]) / max(labels.sum(), 1)
    return float((np.argmax(found >= recall - 1e-9) + 1) / len(labels))


def _resamples(
    labels: np.ndarray, groups: np.ndarray | None, rounds: int, seed: int
) -> Iterator[np.ndarray]:
    """Yield row indices drawn with replacement, whole groups at a time when groups are given.

    Edits by one company resemble each other. Drawing companies instead of edits keeps the
    intervals honest about how few independent examples there are.
    """
    generator = np.random.default_rng(seed)
    keys = np.arange(len(labels)) if groups is None else np.asarray(groups)
    _, codes = np.unique(keys, return_inverse=True)
    members = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]
    for _ in range(rounds):
        drawn = generator.integers(0, len(members), len(members))
        pick = np.concatenate([members[index] for index in drawn])
        if 0 < labels[pick].sum() < len(pick):
            yield pick


def bootstrap(
    metric: Metric,
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray | None = None,
    rounds: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return the metric with a 95% percentile bootstrap interval."""
    draws = [metric(labels[p], scores[p]) for p in _resamples(labels, groups, rounds, seed)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return metric(labels, scores), float(low), float(high)


def paired_difference(
    metric: Metric,
    labels: np.ndarray,
    ours: np.ndarray,
    theirs: np.ndarray,
    groups: np.ndarray | None = None,
    rounds: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return metric(ours) - metric(theirs) with a 95% paired bootstrap interval."""
    draws = [
        metric(labels[p], ours[p]) - metric(labels[p], theirs[p])
        for p in _resamples(labels, groups, rounds, seed)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return metric(labels, ours) - metric(labels, theirs), float(low), float(high)
