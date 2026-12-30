"""Collect edits to practise on before the small hand-labelled set.

Seven sources, one question ("does this edit change what the text says?"):

* counterfactual rewrites of real clauses, labelled by construction (fineprint.synthetic)
* clauses reworded by back-translation, some of them with a planted change of meaning on top
* clauses with one word replaced by a synonym, or by a word that changes the meaning
* VitaminC revision flagging: Wikipedia edits marked factual or not factual
* IteraTeR: scientific, news and Wikipedia edits, "meaning-changed" against all other intents
* PAWS: sentence pairs with nearly the same words that are, or are not, paraphrases
* edits that Open Terms Archive itself marks as technical (a new capture rule, not a new text)

Only clauses of training companies are used, so nothing from a dev or test company leaks in.

    python scripts/06_build_practice_set.py --edits data/edits.parquet --vitaminc DIR \
        --iterater DIR --paws DIR --reworded data/reworded.parquet \
        --substituted data/substituted.parquet --out data/practice.parquet
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from fineprint.groups import split_of
from fineprint.segment import split_sentences
from fineprint.synthetic import COSMETIC, MATERIAL, Generator

RESHAPING = {name: COSMETIC[name] for name in ("move_condition", "make_passive")}

COLUMNS = ["source", "rule", "old", "new", "doc_type", "heading", "lead_in", "material"]


def _plain(source: str, rule: str, old: str, new: str, material: int) -> tuple:
    return (source, rule, old.strip(), new.strip(), "", "", "", material)


def counterfactuals(edits: pd.DataFrame, count: int, seed: int) -> list[tuple]:
    clauses = edits[(edits.kind == "added") & ~edits.technical].drop_duplicates("new")
    clauses = clauses[clauses.new.str.split().str.len().between(8, 110)]
    clauses = clauses.sample(min(len(clauses), round(count * 1.1)), random_state=seed)
    sentences = [part for text in clauses.new for part in split_sentences(text)]
    generator, rows = Generator(sentences, seed), []
    for row in clauses.itertuples():
        rewrite = generator.draw(row.new)
        if rewrite:
            place = (row.doc_type, row.heading, row.lead_in)
            text = (rewrite.old, rewrite.new)
            rows.append(("synthetic", rewrite.rule, *text, *place, rewrite.material))
    return rows[:count]


def reworded(pairs: pd.DataFrame, seed: int) -> list[tuple]:
    """Whole-clause rewrites that keep the meaning, and the same kind of rewrite that does not.

    Without the second half a model could learn that many changed words mean "cosmetic".
    """
    pairs = pairs[pairs.equivalence > 0.8].sample(frac=1, random_state=seed)
    generator, rows = Generator(pairs.new.tolist(), seed), []
    for place, row in enumerate(pairs.itertuples()):
        reshaped = generator.apply(RESHAPING, row.new)
        new = reshaped[1] if reshaped else row.new
        if place % 2:
            rows.append(("reworded", "none", row.old, new, row.doc_type, "", "", 0))
            continue
        result = generator.apply(MATERIAL, new)
        if result:
            rows.append(("reworded", result[0], row.old, result[1], row.doc_type, "", "", 1))
    return rows


def substituted(pairs: pd.DataFrame) -> list[tuple]:
    """Clauses with one word replaced, where only the meaning of the new word tells the two apart.

    A randomly chosen word never counts as harmless. The entailment model lets too many odd ones
    pass, such as "where the law permits" for "where the law applies".
    """
    same = pairs[(pairs.choice == "closest") & (pairs.equivalence > 0.9)]
    different = pairs[pairs.equivalence < 0.1]
    return [
        ("substituted", row.choice, row.old, row.new, row.doc_type, "", "", material)
        for material, group in ((0, same), (1, different))
        for row in group.itertuples()
    ]


def technical(edits: pd.DataFrame, count: int, seed: int) -> list[tuple]:
    chosen = edits[(edits.kind == "modified") & edits.technical & (edits.similarity > 0.7)]
    chosen = chosen.drop_duplicates(["old", "new"])
    chosen = chosen.groupby("service").sample(frac=1, random_state=seed).groupby("service").head(25)
    chosen = chosen.sample(min(len(chosen), count), random_state=seed)
    return [
        ("technical", "", row.old, row.new, row.doc_type, row.heading, row.lead_in, 0)
        for row in chosen.itertuples()
    ]


def vitaminc(folder: Path, count: int, seed: int) -> list[tuple]:
    groups: dict[str, list[tuple]] = {"factual": [], "not factual": []}
    with open(folder / "train.jsonl", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            old, new = row["sent_a"], row["sent_b"]
            if 6 <= len(old.split()) <= 70 and 6 <= len(new.split()) <= 70 and old != new:
                material = int(row["label"] == "factual")
                groups[row["label"]].append(_plain("vitaminc", "", old, new, material))
    rng = random.Random(seed)
    return [row for rows in groups.values() for row in rng.sample(rows, count // 2)]


def iterater(folder: Path) -> list[tuple]:
    rows = []
    with open(folder / "train.json", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            material = int(row["labels"] == "meaning-changed")
            old, new = row["before_sent"], row["after_sent"]
            if old.strip() and new.strip() and old.strip() != new.strip():
                rows.append(_plain("iterater", row["labels"], old, new, material))
    return rows


def paws(folder: Path, count: int, seed: int) -> list[tuple]:
    pairs = pd.read_parquet(folder / "train.parquet").sample(count, random_state=seed)
    pairs["sentence1"] = pairs.sentence1.str.replace(r"\s+([,.;:!?)])", r"\1", regex=True)
    pairs["sentence2"] = pairs.sentence2.str.replace(r"\s+([,.;:!?)])", r"\1", regex=True)
    return [
        _plain("paws", "", row.sentence1, row.sentence2, 1 - row.label)
        for row in pairs.itertuples()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--vitaminc", type=Path, required=True)
    parser.add_argument("--iterater", type=Path, required=True)
    parser.add_argument("--paws", type=Path, required=True)
    parser.add_argument("--reworded", type=Path, required=True)
    parser.add_argument("--substituted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic-count", type=int, default=10_000)
    parser.add_argument("--vitaminc-count", type=int, default=6_000)
    parser.add_argument("--paws-count", type=int, default=8_000)
    parser.add_argument("--technical-count", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    edits = pd.read_parquet(args.edits)
    split = {service: split_of(service) for service in edits.service.unique()}
    edits = edits[edits.service.map(split) == "train"]
    rows = counterfactuals(edits, args.synthetic_count, args.seed)
    rows += reworded(pd.read_parquet(args.reworded), args.seed)
    rows += substituted(pd.read_parquet(args.substituted))
    rows += technical(edits, args.technical_count, args.seed)
    rows += vitaminc(args.vitaminc, args.vitaminc_count, args.seed)
    rows += iterater(args.iterater)
    rows += paws(args.paws, args.paws_count, args.seed)
    table = pd.DataFrame(rows, columns=COLUMNS).sample(frac=1, random_state=args.seed)
    table.to_parquet(args.out, index=False)
    print(table.groupby(["source", "material"]).size().to_string())


if __name__ == "__main__":
    main()
