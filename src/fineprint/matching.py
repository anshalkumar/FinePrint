"""The three matching routines behind `align`, native or in a web page.

rapidfuzz and scipy do the work on a normal computer. Neither is available to a web page, so the
public site brings its own versions in JavaScript (`site/matching.js`), which a test holds to the
same answers.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np

if sys.platform == "emscripten":
    import fineprint_js
    from pyodide.ffi import to_js

    def similarities(old: Sequence[str], new: Sequence[str]) -> np.ndarray:
        """Wording similarity from 0 to 1 for every pair. Pairs below 0.5 may be given as 0."""
        flat = fineprint_js.similarities(to_js(list(old)), to_js(list(new)))
        return np.asarray(flat.to_py(), dtype=np.float32).reshape(len(old), len(new))

    def coverage(part: str, whole: str) -> float:
        """Similarity, from 0 to 1, of `part` and the stretch of `whole` that fits it best."""
        return fineprint_js.coverage(part, whole)

    def assign(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The one-to-one assignment with the lowest total cost, as rows and columns."""
        flat = to_js(costs.astype(np.float64).ravel())
        rows, columns = fineprint_js.assign(flat, *costs.shape).to_py()
        return np.asarray(rows, dtype=int), np.asarray(columns, dtype=int)

else:
    from rapidfuzz import fuzz, process
    from scipy.optimize import linear_sum_assignment

    def similarities(old: Sequence[str], new: Sequence[str]) -> np.ndarray:
        """Wording similarity from 0 to 1 for every pair. Pairs below 0.5 may be given as 0."""
        return process.cdist(old, new, scorer=fuzz.ratio, dtype=np.float32) / 100.0

    def coverage(part: str, whole: str) -> float:
        """Similarity, from 0 to 1, of `part` and the stretch of `whole` that fits it best."""
        return fuzz.partial_ratio(part, whole) / 100.0

    def assign(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The one-to-one assignment with the lowest total cost, as rows and columns."""
        return linear_sum_assignment(costs)
