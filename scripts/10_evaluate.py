"""Measure the shipped model and everything it is compared with on the test companies.

Every number comes from the small file that ships with the package, not from the larger model it was
made from. Decision thresholds were fixed on dev data before this script was first run. Intervals
resample whole companies, because edits by one company resemble each other.

    python scripts/04_baselines.py --out data/baseline_scores.parquet
    python scripts/10_evaluate.py --baselines data/baseline_scores.parquet
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fineprint.ai_clauses import STATEMENTS, with_lead_in
from fineprint.contrast import passed, read_contrast
from fineprint.encoding import EditText, encode_pair
from fineprint.evaluation import (
    average_precision,
    best_threshold,
    bootstrap,
    f1,
    load_at_recall,
    macro_f1,
    paired_difference,
    roc_auc,
)
from fineprint.outputs import AI, MATERIAL, POSSIBLE
from fineprint.scorer import Scorer

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data" / "annotations"
OURS = "FinePrint"


def encoded(rows: pd.DataFrame) -> list[tuple[str, str]]:
    return [
        encode_pair(EditText(row.old, row.new, row.doc_type, row.heading, row.lead_in))
        for row in rows.itertuples()
    ]


def interval(values: tuple[float, float, float]) -> dict[str, float]:
    return dict(zip(("value", "low", "high"), (round(v, 4) for v in values), strict=True))


# --------------------------------------------------------------------------------------------
# Does the edit change the meaning?
# --------------------------------------------------------------------------------------------


def material_table(edits: pd.DataFrame, methods: dict[str, np.ndarray]) -> list[dict]:
    """One row per method. `methods` holds a score for every labelled edit, in the same order."""
    dev, test = (edits.split == "dev").to_numpy(), (edits.split == "test").to_numpy()
    changed = test & (edits.kind == "modified").to_numpy()
    labels, companies = edits.material.to_numpy(), edits.company.to_numpy()
    rows = []
    for name, scores in methods.items():
        cut = best_threshold(labels[dev], scores[dev])
        rows.append(
            {
                "method": name,
                "average_precision": interval(
                    bootstrap(average_precision, labels[test], scores[test], companies[test])
                ),
                "auc": interval(bootstrap(roc_auc, labels[test], scores[test], companies[test])),
                "macro_f1": round(macro_f1(labels[test], (scores[test] > cut).astype(int)), 4),
                "read_for_90_percent": round(load_at_recall(labels[test], scores[test]), 4),
                "modified_average_precision": interval(
                    bootstrap(
                        average_precision, labels[changed], scores[changed], companies[changed]
                    )
                ),
                "modified_auc": round(roc_auc(labels[changed], scores[changed]), 4),
            }
        )
    return rows


def group_table(labels: np.ndarray, scores: np.ndarray, sure: float, possible: float) -> list[dict]:
    """The three groups of a report: how large they are, and how many edits in them matter."""
    rows = []
    for name, group in (
        ("changes the meaning", scores >= sure),
        ("might change the meaning", (scores >= possible) & (scores < sure)),
        ("keeps the meaning", scores < possible),
    ):
        rows.append(
            {
                "group": name,
                "edits": round(float(group.mean()), 4),
                "that_matter": round(float(labels[group].mean()), 4),
                "of_all_that_matter": round(float(group[labels == 1].mean()), 4),
            }
        )
    return rows


def differences(edits: pd.DataFrame, methods: dict[str, np.ndarray]) -> dict[str, dict]:
    test = (edits.split == "test").to_numpy()
    labels, companies = edits.material.to_numpy()[test], edits.company.to_numpy()[test]
    return {
        name: interval(
            paired_difference(
                average_precision, labels, methods[OURS][test], scores[test], companies
            )
        )
        for name, scores in methods.items()
        if name != OURS
    }


def wilson(hits: float, count: int) -> dict[str, float]:
    """A share with a 95% interval that behaves well for few examples."""
    share, z = hits / count, 1.96
    middle = share + z * z / (2 * count)
    spread = z * np.sqrt(share * (1 - share) / count + z * z / (4 * count * count))
    scale = 1 + z * z / count
    return interval((share, (middle - spread) / scale, (middle + spread) / scale))


def contrast_table(contrast: pd.DataFrame, methods: dict[str, np.ndarray]) -> list[dict]:
    """How often does a real change of meaning score above a rewording of the same sentence?"""
    count = len(contrast) // 2
    return [
        {"method": name, "ranked_right": wilson(float(passed(scores).sum()), count)}
        for name, scores in methods.items()
    ]


def ablation_table(
    edits: pd.DataFrame, ours: np.ndarray, contrast_ours: np.ndarray, runs: Path
) -> list[dict]:
    """What each training step adds. Models trained with several seeds get their mean score."""
    real = pd.concat(
        [pd.read_parquet(runs / f"{step}-labels.parquet") for step in ("ablation", "teachers")],
        axis=1,
    ).loc[edits.index]
    trick = pd.concat(
        [
            pd.read_parquet(runs / f"{step}-contrast-test.parquet")
            for step in ("ablation", "teachers")
        ],
        axis=1,
    )
    real, trick = real.assign(shipped=ours), trick.assign(shipped=contrast_ours)
    test = (edits.split == "test").to_numpy()
    changed = test & (edits.kind == "modified").to_numpy()
    labels, rows = edits.material.to_numpy(), []
    for name, prefix in (
        ("Tiny model, labelled edits only", "labels only"),
        ("Tiny model, practice first", "tiny"),
        ("Tiny model, practice and teachers (shipped)", "shipped"),
        ("Legal BERT, practice first", "legal"),
        ("Larger entailment model", "entailment"),
        ("TF-IDF + logistic regression", "tf-idf"),
        ("Average of the four teachers", "average"),
    ):
        columns = [column for column in real if column.startswith(prefix)]

        def mean(metric, where: np.ndarray, columns=columns) -> float:
            values = [
                metric(labels[where], real[column].to_numpy(float)[where]) for column in columns
            ]
            return round(float(np.mean(values)), 4)

        rows.append(
            {
                "model": name,
                "seeds": len(columns),
                "average_precision": mean(average_precision, test),
                "auc": mean(roc_auc, test),
                "read_for_90_percent": mean(load_at_recall, test),
                "modified_average_precision": mean(average_precision, changed),
                "trick_test": round(float(np.mean([passed(trick[c]).mean() for c in columns])), 4),
            }
        )
    return rows


# --------------------------------------------------------------------------------------------
# What does a clause say about AI training?
# --------------------------------------------------------------------------------------------

_NEGATED = re.compile(r"\b(not|never|no|without|prohibit\w*|won.t|don.t)\b", re.I)
_YOU_MAY_NOT = re.compile(
    r"\b(you|users?|customers?|developers?)\b.{0,60}\b(not|never|agree not|prohibited)\b|"
    r"\bprohibit|\bmay not\b|\bshall not\b",
    re.I,
)
_CHOICE = re.compile(r"\bopt|\bconsent|\bsettings?\b|\bchoose|\bchoice|\bturn off|\bdisable", re.I)
_LEARN = re.compile(r"\b(train|improv|develop|enhanc|fine-?tun)", re.I)


def ai_rules(text: str) -> dict[str, int]:
    """What a careful set of patterns would answer."""
    learns = bool(_LEARN.search(text))
    forbids = learns and bool(_YOU_MAY_NOT.search(text))
    denies = learns and not forbids and bool(_NEGATED.search(text))
    choice = learns and bool(_CHOICE.search(text))
    return {
        "restricts": int(forbids),
        "denies": int(denies),
        "choice": int(choice),
        "permits": int(learns and not forbids and not denies),
    }


def macro(labels: np.ndarray, found: np.ndarray) -> float:
    """The mean F1 of the four labels. Both inputs are flat: four answers per clause."""
    sides = labels.reshape(-1, len(AI)), found.reshape(-1, len(AI))
    return float(
        np.mean([f1(*columns) for columns in zip(*(side.T for side in sides), strict=True)])
    )


def ai_table(scorer: Scorer) -> dict:
    clauses = pd.read_json(ANNOTATIONS / "ai_clauses.jsonl", lines=True).fillna("")
    clauses = clauses[clauses.split == "test"]
    texts = [with_lead_in(row.text, row.lead_in) for row in clauses.itertuples()]
    limits = np.array([scorer.thresholds[name] for name in AI])
    scores = scorer.read_ai(texts)
    found = (scores >= limits).astype(int)
    rules = pd.DataFrame([ai_rules(text) for text in clauses.text])[list(STATEMENTS)].to_numpy()
    truth, words = clauses[list(STATEMENTS)].to_numpy(), scorer.taggers["ai"](texts)
    rows = []
    for column, name in enumerate(STATEMENTS):
        labels, hits = truth[:, column], found[:, column]
        true = int((labels & hits).sum())
        rows.append(
            {
                "label": name,
                "positives": int(labels.sum()),
                "precision": round(true / max(int(hits.sum()), 1), 4),
                "recall": round(true / max(int(labels.sum()), 1), 4),
                "f1": round(f1(labels, hits), 4),
                "f1_rules": round(f1(labels, rules[:, column]), 4),
                "average_precision": round(average_precision(labels, scores[:, column]), 4),
                "average_precision_words": round(average_precision(labels, words[:, column]), 4),
            }
        )
    companies = np.repeat(clauses.company.to_numpy(), len(AI))
    return {
        "clauses": len(clauses),
        "companies": int(clauses.company.nunique()),
        "labels": rows,
        "macro_f1": interval(bootstrap(macro, truth.ravel(), found.ravel(), companies)),
        "macro_f1_rules": interval(bootstrap(macro, truth.ravel(), rules.ravel(), companies)),
    }


# --------------------------------------------------------------------------------------------
# Public benchmarks for the clause types
# --------------------------------------------------------------------------------------------


def multilabel_f1(truth: np.ndarray, found: np.ndarray) -> tuple[float, float]:
    """Return micro and macro F1."""
    micro = f1(truth.ravel(), found.ravel())
    per_label = [f1(truth[:, k], found[:, k]) for k in range(truth.shape[1])]
    return round(micro, 4), round(float(np.mean(per_label)), 4)


def topic_benchmark(scorer: Scorer, group: str, table: pd.DataFrame, column: str) -> dict:
    """Score a public test set with the cut-offs that were chosen on its validation part."""
    tagger = scorer.taggers[group]
    limits = np.array([scorer.thresholds[name] for name in tagger.labels])
    found = (tagger(table.text.tolist()) >= limits).astype(int)
    places = np.arange(len(tagger.labels))
    truth = np.array([np.isin(places, row) for row in table[column]], dtype=int)
    if group == "terms":  # LexGLUE counts "none of the labels" as one more class
        found = np.column_stack([found, found.sum(1) == 0]).astype(int)
        truth = np.column_stack([truth, truth.sum(1) == 0]).astype(int)
    micro, macro_f1 = multilabel_f1(truth, found)
    return {"texts": len(table), "micro_f1": micro, "macro_f1": macro_f1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="for the ablation table")
    parser.add_argument("--unfair-tos", type=Path, default=ROOT / "data" / "unfair_tos")
    parser.add_argument("--opp115", type=Path, default=ROOT / "data" / "opp115")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "metrics.json")
    args = parser.parse_args()

    scorer = Scorer()
    edits = pd.read_json(ANNOTATIONS / "edits.jsonl", lines=True).set_index("edit_id")
    methods = {OURS: scorer.score_pairs(encoded(edits)).astype(float)}
    baselines = pd.read_parquet(args.baselines).loc[edits.index]
    methods |= {name: baselines[name].to_numpy(dtype=float) for name in baselines}

    test = edits[edits.split == "test"]
    result = {
        "test": {
            "edits": len(test),
            "companies": int(test.company.nunique()),
            "material": round(float(test.material.mean()), 4),
            "modified": int((test.kind == "modified").sum()),
        },
        "thresholds": {name: scorer.thresholds[name] for name in (MATERIAL, POSSIBLE)},
        "material": material_table(edits, methods),
        "advantage_in_average_precision": differences(edits, methods),
    }
    result["groups"] = group_table(
        test.material.to_numpy(),
        methods[OURS][(edits.split == "test").to_numpy()],
        scorer.thresholds[MATERIAL],
        scorer.thresholds[POSSIBLE],
    )
    contrast = read_contrast(ROOT / "data" / "contrast" / "test_pairs.jsonl")
    tricks = {OURS: scorer.score_pairs(encoded(contrast))}
    baselines = pd.read_parquet(args.baselines.with_name("baseline_contrast.parquet"))
    tricks |= {name: baselines[name].to_numpy() for name in baselines}
    result["contrast"] = contrast_table(contrast, tricks)
    right = pd.Series(passed(tricks[OURS])).groupby(contrast.category[: len(contrast) // 2])
    result["contrast_by_category"] = right.mean().round(4).to_dict()
    if (args.runs / "teachers-labels.parquet").exists():
        result["ablation"] = ablation_table(edits, methods[OURS], tricks[OURS], args.runs)
    result["ai_clauses"] = ai_table(scorer)
    for name, group, folder, column in (
        ("unfair_tos", "terms", args.unfair_tos, "labels"),
        ("opp115", "privacy", args.opp115, "label"),
    ):
        if group in scorer.taggers:
            table = pd.read_parquet(folder / "test.parquet")
            result[name] = topic_benchmark(scorer, group, table, column)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    for row in result["material"]:
        ap, modified = row["average_precision"], row["modified_average_precision"]
        print(
            f"{row['method']:<36} AP {ap['value']:.3f} [{ap['low']:.3f}, {ap['high']:.3f}]  "
            f"AUC {row['auc']['value']:.3f}  F1 {row['macro_f1']:.3f}  "
            f"read {row['read_for_90_percent']:.2f}  modified AP {modified['value']:.3f}"
        )
    print(json.dumps({key: result[key] for key in result if key != "material"}))


if __name__ == "__main__":
    main()
