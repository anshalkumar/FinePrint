"""Check the labels yourself: read random edits, answer first, then compare.

    python scripts/audit_labels.py --count 30 --split test
    python scripts/audit_labels.py --report          # agreement of the stored second pass

Answers are appended to data/annotations/audit.csv, so several sittings add up.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from fineprint.diffing import render, word_diff

FOLDER = Path(__file__).resolve().parents[1] / "data" / "annotations"


def agreement(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Return raw agreement and Cohen's kappa."""
    observed = float((first == second).mean())
    p, q = first.mean(), second.mean()
    expected = p * q + (1 - p) * (1 - q)
    return observed, (observed - expected) / (1 - expected) if expected < 1 else 1.0


def report(edits: pd.DataFrame, path: Path) -> None:
    second = pd.read_csv(path).drop_duplicates("edit_id", keep="last")
    joined = edits.merge(second[["edit_id", "second"]], on="edit_id")
    if joined.empty:
        print(f"{path.name}: no answers yet")
        return
    raw, kappa = agreement(joined.material.to_numpy(), joined.second.to_numpy())
    print(f"{path.name}: {len(joined)} edits, agreement {raw:.1%}, Cohen's kappa {kappa:.2f}")
    for row in joined[joined.material != joined.second].itertuples():
        print(f"  label {row.material}, second reading {row.second}: {show(row)[:160]}")


def show(row) -> str:
    if row.kind == "modified":
        return render(word_diff(row.old, row.new), context=12)
    return row.new or row.old


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    edits = pd.read_json(FOLDER / "edits.jsonl", lines=True)
    if args.report:
        for name in ("second_pass.csv", "audit.csv"):
            if (FOLDER / name).exists():
                report(edits, FOLDER / name)
        return

    sample = edits[edits.split == args.split].sample(args.count, random_state=args.seed)
    target = FOLDER / "audit.csv"
    fresh = not target.exists()
    with open(target, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(["number", "edit_id", "second"])
        for place, row in enumerate(sample.itertuples(), 1):
            print(f"\n[{place}/{args.count}] {row.kind} clause, {row.doc_type} > {row.heading}")
            if row.lead_in:
                print(f"  under: {row.lead_in}")
            print(f"  {show(row)}")
            answer = ""
            while answer not in {"y", "n", "s", "q"}:
                answer = input("Does it change the reader's rights or duties? [y/n/skip/quit] ")
                answer = answer.strip().lower()[:1]
            if answer == "q":
                break
            if answer != "s":
                writer.writerow([row.number, row.edit_id, int(answer == "y")])
                print(f"  label: {'material' if row.material else 'not material'}")
    report(edits, target)


if __name__ == "__main__":
    main()
