"""Draw a second round of training edits: half at random, half where a simple model is unsure.

Only companies of the training split are used, so the dev and test sets stay as they were.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from fineprint.baselines import bags, fit_tfidf
from fineprint.diffing import render, word_diff
from fineprint.groups import company_of, split_of

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    """Import a numbered script, whose name is not a valid module name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=420)
    parser.add_argument("--per-company", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    sampling = load_script("02_sample_for_annotation")

    known = pd.read_json(ROOT / "data/annotations/edits.jsonl", lines=True)
    pool = sampling.load_population(args.edits)
    pool = pool[pool.service.map({s: split_of(s) for s in pool.service.unique()}) == "train"]
    pool = pool[~pool.edit_id.isin(known.edit_id)]
    pool["company"] = pool.service.map(company_of)
    pool = pool.sample(frac=1, random_state=args.seed).drop_duplicates(["doc_id", "step"])
    pool = pool[pool.groupby("company").cumcount() < 60]

    pool["guess"] = fit_tfidf(known).predict_proba(bags(pool))[:, 1]
    unsure = pool[(pool.guess - 0.5).abs() < 0.17]
    chosen = unsure[unsure.groupby("company").cumcount() < args.per_company // 2]
    chosen = chosen.head(args.size // 2).assign(reason="unsure")
    rest = pool[~pool.edit_id.isin(chosen.edit_id)]
    rest = rest[rest.groupby("company").cumcount() < args.per_company // 2 + 1]
    sample = pd.concat([chosen, rest.head(args.size - len(chosen)).assign(reason="random")])
    sample = sample.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    sample["number"] = sample.index + 2001
    sample["split"] = "train"
    sample.to_json(
        args.out / "sample_round2.jsonl", orient="records", lines=True, force_ascii=False
    )

    short = {"Terms of Service": "ToS", "Privacy Policy": "PP", "Community Guidelines": "CG"}
    with open(args.out / "sheet_round2.txt", "w", encoding="utf-8") as sheet:
        for row in sample.itertuples():
            lead = f"<{row.lead_in[-50:]}> " if row.lead_in else ""
            if row.kind == "modified":
                body = render(word_diff(row.old, row.new), context=7)[:430]
            else:
                body = (row.new or row.old)[:240]
            where = f"{short.get(row.doc_type, row.doc_type[:12])}|{row.heading[:24]}"
            sheet.write(f"{row.number - 2000} {row.kind[0].upper()} [{where}] {lead}{body}\n")
    print(sample.groupby(["reason", "kind"]).size().unstack(), sample.company.nunique())


if __name__ == "__main__":
    main()
