"""Score the labelled edits and the trick test with eight simple methods.

python scripts/04_baselines.py --out data/baseline_scores.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fineprint.baselines import all_scores, fit_tfidf
from fineprint.contrast import read_contrast

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    edits = pd.read_json(ROOT / "data/annotations/edits.jsonl", lines=True)
    edits = edits.set_index("edit_id")
    tfidf = fit_tfidf(edits)
    all_scores(edits, tfidf).to_parquet(args.out)

    contrast = read_contrast(ROOT / "data/contrast/test_pairs.jsonl")
    all_scores(contrast, tfidf).to_parquet(args.out.with_name("baseline_contrast.parquet"))
    print(f"scored {len(edits)} labelled edits and {len(contrast)} trick edits")


if __name__ == "__main__":
    main()
