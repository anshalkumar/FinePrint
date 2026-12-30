"""Train the two models that ship. Each step saves its result, so they can be rerun alone.

1. practice   Two models learn "does this edit change what the text says?" from about 40,000
              practice edits (scripts/06_build_practice_set.py): the tiny entailment model that will
              become the product, and a legal BERT that becomes one of its teachers.
2. teachers   Four kinds of model learn the labelled edits: the tiny model itself, the legal BERT,
              a larger entailment model, and TF-IDF with logistic regression. They make different
              mistakes, so their average beats each of them. They then score 20,000 unlabelled
              edits.
3. student    The tiny model learns from the averaged scores, the labelled edits and the rewritten
              clauses at once. It also learns to check clauses against four statements about AI
              training. That is the same question it already answers for edits: does the second text
              follow from the first?
4. tags       Linear models learn the clause types from two public data sets, and give a second
              opinion on the AI clauses.

Only training companies are ever trained on. The dev companies choose the decision thresholds
(scripts/09_export.py) and the test companies are left for scripts/10_evaluate.py.

    python scripts/08_train.py practice teachers student tags
    python scripts/08_train.py ablation     # the tiny model without practice and teachers
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fineprint import tagger
from fineprint.ai_clauses import STATEMENTS, with_lead_in
from fineprint.baselines import bags, fit_tfidf
from fineprint.contrast import read_contrast
from fineprint.encoding import EditText, encode_inline, encode_pair
from fineprint.groups import split_of
from fineprint.outputs import AI, PRIVACY_TOPICS, TERMS_TOPICS
from fineprint.training import (
    Example,
    Settings,
    fit,
    load,
    load_entailment,
    predict,
)

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("practice", "teachers", "ablation", "student", "tags")


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


def encoded(rows: pd.DataFrame, view=encode_pair, context: int = 24) -> list:
    return [
        view(EditText(row.old, row.new, row.doc_type, row.heading, row.lead_in), context)
        for row in rows.itertuples()
    ]


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-4, 1 - 1e-4)
    return np.log(clipped / (1 - clipped))


# --------------------------------------------------------------------------------------------
# Step 1: practice
# --------------------------------------------------------------------------------------------


def practice(args) -> None:
    """A finished model is kept. Delete its folder to train it again."""
    rows = pd.read_parquet(args.practice_set)
    for name, start, view, rate in (
        ("practice-small", lambda: load_entailment(args.base), encode_pair, 1e-4),
        ("practice-legal", lambda: load(args.legal, inline=True), encode_inline, 5e-5),
    ):
        if (args.runs / name).exists():
            say(f"{name} is already there")
            continue
        tokenizer, model = start()
        examples = [
            Example(text, [float(target)])
            for text, target in zip(encoded(rows, view, context=16), rows.material, strict=True)
        ]
        say(f"{name}: {len(examples)} examples")
        settings = Settings(epochs=1, batch=32, learning_rate=rate, max_length=160)
        fit(tokenizer, model, examples, settings, log=say)
        model.save_pretrained(args.runs / name)
        tokenizer.save_pretrained(args.runs / name)


# --------------------------------------------------------------------------------------------
# Step 2: teachers
# --------------------------------------------------------------------------------------------


def choose_pool(args) -> pd.DataFrame:
    """Unlabelled edits of the training companies."""
    columns = ["service", "doc_type", "kind", "technical", "old", "new", "heading", "lead_in"]
    edits = pd.read_parquet(args.edits, columns=columns)
    edits = edits[~edits.technical].drop_duplicates(["old", "new"])
    split = {service: split_of(service) for service in edits.service.unique()}
    edits = edits[edits.service.map(split) == "train"]
    labelled = set(zip(args.labels.old, args.labels.new, strict=True))
    fresh = [pair not in labelled for pair in zip(edits.old, edits.new, strict=True)]
    # A few services with very long histories would otherwise fill the whole pool. Changed clauses
    # are harder to judge than added or removed ones, so they make up half of it.
    edits = edits[fresh].sample(frac=1, random_state=0)
    edits = edits.groupby(["service", "kind"]).head(args.pool // 40)
    changed = edits[edits.kind == "modified"].head(args.pool // 2)
    others = edits[edits.kind != "modified"].head(args.pool - len(changed))
    return pd.concat([changed, others], ignore_index=True).drop(columns="technical")


def learn_labels(args, start, view, settings: Settings, tables: dict) -> dict[str, np.ndarray]:
    """Fine-tune one model on the labelled training edits and score every table with it."""
    tokenizer, model = start()
    train = args.labels[args.labels.split == "train"]
    examples = [
        Example(text, [float(target)])
        for text, target in zip(encoded(train, view), train.material, strict=True)
    ]
    fit(tokenizer, model, examples, settings)
    return {
        name: predict(tokenizer, model, encoded(table, view), max_length=settings.max_length)[:, 0]
        for name, table in tables.items()
    }


def comparison_tables(args) -> dict[str, pd.DataFrame]:
    """The labelled edits and both trick tests, scored only for the tables in 10_evaluate.py."""
    folder = ROOT / "data" / "contrast"
    return {
        "labels": args.labels.set_index("edit_id"),
        "contrast-dev": read_contrast(folder / "dev_pairs.jsonl"),
        "contrast-test": read_contrast(folder / "test_pairs.jsonl"),
    }


def average_by_kind(scores: pd.DataFrame) -> pd.Series:
    """Average the log-odds so that every kind of model counts once, however many seeds it has."""
    kinds = [name.rsplit(" ", 1)[0] for name in scores]
    average = logit(scores).T.groupby(kinds).mean().mean()
    return 1 / (1 + np.exp(-average))


def teachers(args) -> None:
    pool = choose_pool(args)
    tables = {"pool": pool, **comparison_tables(args)}
    scores = {name: {} for name in tables}

    def teach(kind: str, seeds: int, start, view, rate: float, max_length: int) -> None:
        for seed in range(seeds):
            settings = Settings(epochs=5, learning_rate=rate, seed=seed, max_length=max_length)
            for name, values in learn_labels(args, start, view, settings, tables).items():
                scores[name][f"{kind} {seed}"] = values
            say(f"teacher {kind} {seed} scored {len(pool)} edits")

    tiny, legal = args.runs / "practice-small", args.runs / "practice-legal"
    teach("tiny", 3, lambda: load(tiny), encode_pair, 1e-4, 224)
    teach("legal", 3, lambda: load(legal, inline=True), encode_inline, 4e-5, 192)
    teach("entailment", 1, lambda: load_entailment(args.entailment), encode_pair, 4e-5, 224)
    tfidf = fit_tfidf(args.labels)
    for name, table in tables.items():
        scores[name]["tf-idf 0"] = tfidf.predict_proba(bags(table))[:, 1]
    for name, table in tables.items():
        found = pd.DataFrame(scores[name], index=table.index)
        found["average"] = average_by_kind(found)
        if name == "pool":
            found = pd.concat([table, found], axis=1)
        found.to_parquet(args.runs / f"teachers-{name}.parquet")


def ablation(args) -> None:
    """The tiny model taught by the labels alone. With practice, it is one of the teachers."""
    tables = comparison_tables(args)
    scores = {name: {} for name in tables}
    for seed in range(3):
        settings = Settings(epochs=5, learning_rate=1e-4, seed=seed, max_length=224)
        found = learn_labels(
            args, lambda: load_entailment(args.base), encode_pair, settings, tables
        )
        for name, values in found.items():
            scores[name][f"labels only {seed}"] = values
        say(f"tiny model without practice, seed {seed} done")
    for name, table in tables.items():
        found = pd.DataFrame(scores[name], index=table.index)
        found.to_parquet(args.runs / f"ablation-{name}.parquet")


# --------------------------------------------------------------------------------------------
# Step 3: student
# --------------------------------------------------------------------------------------------


def ai_clauses(split: str) -> pd.DataFrame:
    clauses = pd.read_json(ROOT / "data" / "annotations" / "ai_clauses.jsonl", lines=True)
    return clauses[clauses.split == split].fillna("")


def statement_examples() -> list[Example]:
    """Does the statement follow from the clause? The model gives 1 when it does not."""
    examples = []
    for row in ai_clauses("train").itertuples():
        for name, statement in STATEMENTS.items():
            says_so = getattr(row, name)
            for clause in (with_lead_in(row.text, row.lead_in), row.text):
                weight = 2.0 if says_so else 1.0  # most statements do not follow
                examples.append(Example((clause, statement), [1.0 - says_so], weight))
    return examples


def student(args) -> None:
    rows = pd.read_parquet(args.runs / "teachers-pool.parquet")
    examples = [
        Example(pair, [score]) for pair, score in zip(encoded(rows), rows.average, strict=True)
    ]
    # Rewrites of real clauses keep the model honest about single words and full rewordings.
    rows = pd.read_parquet(args.practice_set)
    rows = rows[rows.source.isin(["reworded", "substituted"])]
    examples += [
        Example(pair, [float(target)], weight=0.5)
        for pair, target in zip(encoded(rows), rows.material, strict=True)
    ]
    rows = args.labels[args.labels.split == "train"]
    for pair, target in zip(encoded(rows), rows.material, strict=True):
        examples += [Example(pair, [float(target)], weight=2.0)] * 3
    examples += statement_examples()
    say(f"student: {len(examples)} examples")

    tokenizer, model = load(args.runs / "practice-small")
    settings = Settings(epochs=3, batch=32, learning_rate=1e-4, max_length=192)
    fit(tokenizer, model, examples, settings, log=say)
    model.save_pretrained(args.runs / "student")
    tokenizer.save_pretrained(args.runs / "student")


# --------------------------------------------------------------------------------------------
# Step 4: what is a clause about?
# --------------------------------------------------------------------------------------------


def tags(args) -> None:
    """Linear models for the clause types, and a second opinion on the AI clauses."""
    found = {}
    for name, folder, labels, column in (
        ("terms", args.unfair_tos, TERMS_TOPICS, "labels"),
        ("privacy", args.opp115, PRIVACY_TOPICS, "label"),
    ):
        if name == "privacy" and args.skip_opp115:
            continue
        table = pd.read_parquet(folder / "train.parquet")
        targets = np.array([np.isin(np.arange(len(labels)), row) for row in table[column]], int)
        found[name] = tagger.fit(table.text.tolist(), targets, labels)
    rows = ai_clauses("train")
    texts = [with_lead_in(row.text, row.lead_in) for row in rows.itertuples()]
    found["ai"] = tagger.fit(texts, rows[list(STATEMENTS)].to_numpy(), AI, seen_in=1)
    tagger.save(args.runs / "tags.npz", found)
    for name, model in found.items():
        say(f"tags: {name} has {len(model.vocabulary)} terms and {len(model.labels)} labels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("steps", nargs="+", choices=STEPS)
    parser.add_argument("--base", default="MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33")
    parser.add_argument("--legal", default="nlpaueb/legal-bert-small-uncased")
    parser.add_argument("--entailment", default="cross-encoder/nli-deberta-v3-xsmall")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--edits", type=Path, default=ROOT / "data" / "edits.parquet")
    parser.add_argument("--practice-set", type=Path, default=ROOT / "data" / "practice.parquet")
    parser.add_argument("--unfair-tos", type=Path, default=ROOT / "data" / "unfair_tos")
    parser.add_argument("--opp115", type=Path, default=ROOT / "data" / "opp115")
    parser.add_argument("--skip-opp115", action="store_true", help="it is for research use only")
    parser.add_argument("--pool", type=int, default=20_000)
    args = parser.parse_args()

    args.runs.mkdir(parents=True, exist_ok=True)
    args.labels = pd.read_json(ROOT / "data" / "annotations" / "edits.jsonl", lines=True)
    for step in STEPS:
        if step in args.steps:
            say(f"step: {step}")
            globals()[step](args)


if __name__ == "__main__":
    main()
