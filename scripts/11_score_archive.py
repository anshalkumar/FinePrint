"""Run the shipped models over every edit in the archive.

The same edit often shows up in several documents, so each distinct input is scored once.

    python scripts/11_score_archive.py --edits data/edits.parquet --out data/edit_scores.parquet
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fineprint.encoding import EditText
from fineprint.outputs import ALL
from fineprint.scorer import Scorer

CHUNK = 512
_scorer: Scorer | None = None


def _start() -> None:
    global _scorer
    _scorer = Scorer(threads=1)


def _score(rows: list[tuple]) -> np.ndarray:
    found = _scorer([EditText(*row) for row in rows])
    return np.column_stack([found[name] for name in ALL])


def score(table: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Return one column per output, aligned with the rows of `table`."""
    columns = (table.old, table.new, table.doc_type, table.heading, table.lead_in)
    rows = list(zip(*columns, strict=True))
    # Neighbours of similar length share a batch, so little time goes into padding.
    unique = sorted(set(rows), key=lambda row: len(row[0]) + len(row[1]))
    chunks = [unique[start : start + CHUNK] for start in range(0, len(unique), CHUNK)]
    with ProcessPoolExecutor(workers, initializer=_start) as pool:
        scores = np.concatenate(list(pool.map(_score, chunks)))
    place = {row: index for index, row in enumerate(unique)}
    return pd.DataFrame(scores[[place[row] for row in rows]], columns=ALL, index=table.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    started = time.time()
    edits = pd.read_parquet(args.edits)
    edits = edits[~edits.technical].reset_index(drop=True)
    scores = score(edits, args.workers)
    pd.concat([edits[["edit_id"]], scores], axis=1).to_parquet(args.out)
    print(f"{len(edits)} edits scored in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
