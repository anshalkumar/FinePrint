"""Merge the label sheets with the sampled edits into one annotated dataset."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

COLUMNS = [
    "number",
    "round",
    "edit_id",
    "split",
    "company",
    "service",
    "doc_type",
    "collection",
    "commit_old",
    "commit_new",
    "time_new",
    "kind",
    "similarity",
    "heading",
    "lead_in",
    "old",
    "new",
]
DIRECTION = {"-": "worse", "+": "better", "=": "neutral"}


def read_labels(folder: Path) -> dict[int, str]:
    """Read `number:code` pairs. Codes: 0 not material, - + = material, ? unclear."""
    labels: dict[int, str] = {}
    for path in sorted(folder.glob("*.txt")):
        for number, code in re.findall(r"(\d+):([0=+?-])", path.read_text()):
            if int(number) in labels:
                raise ValueError(f"item {number} labelled twice")
            labels[int(number)] = code
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, nargs="+", required=True, help="one per round")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rounds = [pd.read_json(path, lines=True, dtype={"edit_id": str}) for path in args.sample]
    sample = pd.concat(
        [table.assign(round=place)[COLUMNS] for place, table in enumerate(rounds, 1)],
        ignore_index=True,
    )
    labels = read_labels(args.labels)
    missing = sorted(set(sample["number"]) - set(labels))
    if missing:
        raise SystemExit(f"missing labels: {missing[:20]}")
    sample["code"] = sample["number"].map(labels)
    unclear = sample["code"] == "?"
    sample = sample[~unclear].copy()
    sample["material"] = (sample["code"] != "0").astype(int)
    sample["direction"] = sample["code"].map(DIRECTION)
    sample.drop(columns=["code"]).to_json(args.out, orient="records", lines=True, force_ascii=False)
    print(f"{len(sample)} labelled edits, {int(unclear.sum())} unclear items left out")
    print(sample.groupby("split")["material"].agg(["size", "mean"]).round(3))
    print(sample.groupby("kind")["material"].agg(["size", "mean"]).round(3))
    print(sample["direction"].value_counts().to_dict())


if __name__ == "__main__":
    main()
