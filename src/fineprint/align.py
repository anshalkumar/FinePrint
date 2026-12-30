"""Pair removed clauses with the added clauses that replaced them.

Matching is one-to-one on wording similarity, solved as an assignment problem so that a clause goes
to its best partner overall rather than to whichever one came first. Sentences that were split or
merged are then folded back into their pair, because "A and B." -> "A. B." is one edit, not two.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz, process
from scipy.optimize import linear_sum_assignment

from fineprint.segment import Clause


@dataclass(slots=True)
class Edit:
    """One clause-level change. `old` is empty for additions and `new` for removals."""

    old: list[Clause]
    new: list[Clause]
    similarity: float

    @property
    def kind(self) -> str:
        if self.old and self.new:
            return "modified"
        return "added" if self.new else "removed"

    @property
    def old_text(self) -> str:
        return " ".join(clause.text for clause in self.old)

    @property
    def new_text(self) -> str:
        return " ".join(clause.text for clause in self.new)

    @property
    def heading(self) -> str:
        return (self.new or self.old)[0].heading

    @property
    def lead_in(self) -> str:
        return (self.new or self.old)[0].lead_in


def _wording_similarity(old: Sequence[Clause], new: Sequence[Clause]) -> np.ndarray:
    scores = process.cdist(
        [clause.key for clause in old],
        [clause.key for clause in new],
        scorer=fuzz.ratio,
        dtype=np.float32,
    )
    return scores / 100.0


def _coverage(part: str, whole: str) -> float:
    """Share of the words in `part` that also occur, in order, inside `whole`."""
    return fuzz.partial_ratio(part, whole) / 100.0 if len(part) <= len(whole) else 0.0


def align(
    old: Sequence[Clause],
    new: Sequence[Clause],
    threshold: float = 0.55,
    fold_threshold: float = 0.9,
) -> list[Edit]:
    """Pair clauses and return every edit, in the order of the new document."""
    edits: list[Edit] = []
    free_old, free_new = list(range(len(old))), list(range(len(new)))
    if old and new:
        same_heading = np.array(
            [[0.03 * (a.heading == b.heading) for b in new] for a in old], dtype=np.float32
        )
        scores = _wording_similarity(old, new) + same_heading
        rows, columns = linear_sum_assignment(-np.where(scores >= threshold, scores, 0.0))
        for row, column in zip(rows, columns, strict=True):
            if scores[row, column] >= threshold:
                similarity = min(float(scores[row, column]), 1.0)
                edits.append(Edit([old[row]], [new[column]], similarity))
                free_old.remove(row)
                free_new.remove(column)

    # Fold the leftover half of a split or merged sentence into the pair it came from.
    for free, side, other in ((free_new, new, "old"), (free_old, old, "new")):
        for index in free[:]:
            clause = side[index]
            if len(clause.key.split()) < 4:
                continue
            best, best_score = None, fold_threshold
            for edit in edits:
                if not (edit.old and edit.new):
                    continue
                whole = " ".join(part.key for part in getattr(edit, other))
                score = _coverage(clause.key, whole)
                if score > best_score:
                    best, best_score = edit, score
            if best is not None:
                (best.new if other == "old" else best.old).append(clause)
                free.remove(index)

    edits += [Edit([old[index]], [], 0.0) for index in free_old]
    edits += [Edit([], [new[index]], 0.0) for index in free_new]

    order_new = {id(clause): place for place, clause in enumerate(new)}
    order_old = {id(clause): place for place, clause in enumerate(old)}
    for edit in edits:
        edit.old.sort(key=lambda clause: order_old[id(clause)])
        edit.new.sort(key=lambda clause: order_new[id(clause)])

    def position(edit: Edit) -> float:
        if edit.new:
            return order_new[id(edit.new[0])]
        return order_old[id(edit.old[0])] * len(new) / max(len(old), 1)

    return sorted(edits, key=position)
