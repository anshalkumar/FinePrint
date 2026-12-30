"""Draw the edits to label: a random update, then a random edit inside it.

Sampling updates first keeps one 1,700-edit rewrite from drowning out a thousand small updates, and
matches how a reader meets edits: one update at a time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fineprint.diffing import render, word_diff
from fineprint.groups import company_of, split_of

CORE = ("Terms of Service", "Privacy Policy")


def load_population(path: Path) -> pd.DataFrame:
    """Durable, non-technical edits with real text changes, one row per distinct edit."""
    edits = pd.read_parquet(path)
    edits = edits[~edits["technical"] & (edits["old"] != edits["new"])]
    longest = edits[["old", "new"]].map(len).max(axis=1)
    edits = edits[longest.between(12, 1800)]
    return edits.drop_duplicates(["old", "new"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=840)
    parser.add_argument("--per-service", type=int, default=6)
    parser.add_argument("--core-share", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    population = load_population(args.edits)
    population["company"] = population["service"].map(company_of)
    shuffled = population.sample(frac=1.0, random_state=args.seed)
    one_per_update = shuffled.drop_duplicates(["doc_id", "step"])
    one_per_update = one_per_update.sample(frac=1.0, random_state=args.seed + 1)
    one_per_update = one_per_update[one_per_update.groupby("company").cumcount() < args.per_service]
    core = one_per_update["doc_type"].isin(CORE)
    wanted = round(args.size * args.core_share)
    sample = pd.concat(
        [one_per_update[core].head(wanted), one_per_update[~core].head(args.size - wanted)]
    ).sample(frac=1.0, random_state=args.seed + 2)
    sample = sample.reset_index(drop=True)
    sample["number"] = sample.index + 1
    sample["split"] = sample["service"].map(split_of)

    args.out.mkdir(parents=True, exist_ok=True)
    columns = [
        "number",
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
    sample[columns].to_json(
        args.out / "sample.jsonl", orient="records", lines=True, force_ascii=False
    )

    short = {"Terms of Service": "ToS", "Privacy Policy": "PP"}
    with open(args.out / "sheet.txt", "w", encoding="utf-8") as sheet:
        for row in sample.itertuples():
            where = f"{short.get(row.doc_type, row.doc_type)}|{row.heading[:32]}"
            lead = f"<{row.lead_in[-60:]}> " if row.lead_in else ""
            if row.kind == "modified":
                body = render(word_diff(row.old, row.new), context=9)[:620]
            else:
                body = (row.new or row.old)[:360]
            sheet.write(f"{row.number} {row.kind[0].upper()} [{where}] {lead}{body}\n")
    print(sample.groupby(["split", "kind"]).size().unstack())
    print("companies:", sample["company"].nunique())


if __name__ == "__main__":
    main()
