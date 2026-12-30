"""The trick test: every sentence comes with a harmless rewording and with a small real change.

A method passes a sentence when it scores the real change above the rewording. Guessing gives 50%.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_contrast(path: Path) -> pd.DataFrame:
    """Two edits per sentence: all rewordings first, then all real changes in the same order."""
    pairs = pd.read_json(path, lines=True)
    parts = [
        pairs[["category", "old"]].assign(new=pairs[column], material=material)
        for material, column in enumerate(("same_meaning", "new_meaning"))
    ]
    return pd.concat(parts, ignore_index=True).assign(
        kind="modified", doc_type="", heading="", lead_in=""
    )


def passed(scores: np.ndarray) -> np.ndarray:
    """1 for every sentence that was ranked right, 0 for the others and 0.5 for a tie."""
    same, different = np.split(np.asarray(scores), 2)
    return (different > same) + 0.5 * (different == same)
