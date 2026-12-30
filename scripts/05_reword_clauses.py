"""Make natural rewrites of real clauses, and let an entailment model say which keep the meaning.

Rules (fineprint.synthetic) can only make the edits someone thought of. Two models add variety:

* reworded: a clause is translated into German or French and back. Companies often rewrite clauses
  in plainer language, and a model that has only seen small edits calls each such rewrite important.
* substituted: a masked language model replaces one word with another that fits the sentence, once
  with the closest word and once with a random one. "Your approximate location" may become "your
  rough location" and "your exact location": two one-word edits, and only one of them matters.

    python scripts/05_reword_clauses.py --edits data/edits.parquet --models DIR --out data
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    MarianMTModel,
    MarianTokenizer,
)

from fineprint.groups import split_of
from fineprint.segment import canonical, split_sentences
from fineprint.synthetic import is_substantive

ROUTES = (("opus-mt-en-de", "opus-mt-de-en"), ("opus-mt-en-fr", "opus-mt-fr-en"))
JUDGE = "cross-encoder/nli-deberta-v3-xsmall"


@torch.no_grad()
def translate(texts: list[str], folder: Path, batch: int = 48) -> list[str]:
    tokenizer = MarianTokenizer.from_pretrained(folder)
    model = MarianMTModel.from_pretrained(folder, dtype=torch.float32).eval()
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    result = [""] * len(texts)
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        inputs = tokenizer(
            [texts[index] for index in chosen],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = model.generate(**inputs, num_beams=1, do_sample=False, max_new_tokens=140)
        for index, text in zip(
            chosen, tokenizer.batch_decode(output, skip_special_tokens=True), strict=True
        ):
            result[index] = text
    return result


@torch.no_grad()
def equivalence(old: list[str], new: list[str], batch: int = 64) -> list[float]:
    """min(P(old entails new), P(new entails old))"""
    tokenizer = AutoTokenizer.from_pretrained(JUDGE)
    model = AutoModelForSequenceClassification.from_pretrained(JUDGE, dtype=torch.float32).eval()
    entailment = next(k for k, v in model.config.id2label.items() if v.lower() == "entailment")
    order = sorted(range(len(old)), key=lambda index: len(old[index]))
    scores = [0.0] * len(old)
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        a, b = [old[i] for i in chosen], [new[i] for i in chosen]
        inputs = tokenizer(
            a + b, b + a, truncation=True, max_length=200, padding=True, return_tensors="pt"
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            entails = model(**inputs).logits.float().softmax(-1)[:, entailment]
        for place, index in enumerate(chosen):
            scores[index] = float(min(entails[place], entails[place + len(chosen)]))
    return scores


_WORD = re.compile(r"(?<![\w-])[a-z]{4,}(?![\w-])")
_DULL = re.compile(
    r"that|this|these|those|with|from|will|shall|must|have|been|were|when|where|which|your|their|"
    r"they|them|such|other|than|then|also|into|upon|about|each|more|most|only|some|very|what|while|"
    r"would|could|should|there|here|does|being|both|between|because|however|therefore"
)


@torch.no_grad()
def substitute(
    texts: list[str], name: str, seed: int, batch: int = 64
) -> list[tuple[str | None, str | None]]:
    """Replace one content word per text with two other words that a masked language model expects.

    The first is the one closest to the old word, often a synonym. The second is picked at random.
    """
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForMaskedLM.from_pretrained(name, dtype=torch.float32).eval()
    known = tokenizer.get_vocab()
    words = {index: word for word, index in known.items() if re.fullmatch(r"[a-z]{3,}", word)}
    vectors = torch.nn.functional.normalize(model.get_input_embeddings().weight, dim=-1)
    places: list[re.Match | None] = []
    for text in texts:
        found = [
            m for m in _WORD.finditer(text) if not _DULL.fullmatch(m.group()) and m.group() in known
        ]
        places.append(rng.choice(found) if found else None)
    result: list[tuple[str | None, str | None]] = [(None, None)] * len(texts)
    order = [index for index in range(len(texts)) if places[index]]
    order.sort(key=lambda index: len(texts[index]))
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        masked = [
            texts[i][: places[i].start()] + tokenizer.mask_token + texts[i][places[i].end() :]
            for i in chosen
        ]
        inputs = tokenizer(
            masked, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        logits = model(**inputs).logits
        for row, index in enumerate(chosen):
            spot = (inputs["input_ids"][row] == tokenizer.mask_token_id).nonzero()
            if not len(spot):
                continue
            match = places[index]
            old = match.group()
            best = logits[row, spot[0, 0]].topk(40).indices.tolist()
            fits = [i for i in best if i in words and words[i][:4] != old[:4]]
            if fits:
                closest = max(fits, key=lambda i: float(vectors[i] @ vectors[known[old]]))
                result[index] = tuple(
                    texts[index][: match.start()] + words[i] + texts[index][match.end() :]
                    for i in (closest, rng.choice(fits[:15]))
                )
    return result


def sentences(edits: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Distinct sentences from the training companies."""
    edits = edits.sample(frac=1, random_state=seed)
    rows = [
        (row.doc_type, sentence)
        for row in edits.head(3 * count).itertuples()
        for sentence in split_sentences(row.new)
        if 9 <= len(sentence.split()) <= 48 and sentence.upper() != sentence
    ]
    table = pd.DataFrame(rows, columns=["doc_type", "old"]).drop_duplicates("old")
    return table.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="folder with the opus-mt models")
    parser.add_argument("--masked", default="nlpaueb/legal-bert-small-uncased")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reworded", type=int, default=5000)
    parser.add_argument("--substituted", type=int, default=7000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    edits = pd.read_parquet(args.edits, columns=["service", "doc_type", "kind", "technical", "new"])
    edits = edits[(edits.kind == "added") & ~edits.technical].drop_duplicates("new")
    split = {service: split_of(service) for service in edits.service.unique()}
    edits = edits[edits.service.map(split) == "train"]

    def judge_and_save(pairs: pd.DataFrame, name: str) -> None:
        pairs = pairs[pairs.old.map(canonical) != pairs.new.map(canonical)].reset_index(drop=True)
        pairs["equivalence"] = equivalence(pairs.old.tolist(), pairs.new.tolist())
        pairs.to_parquet(args.out / name, index=False)
        same = (pairs.equivalence > 0.8).sum()
        print(f"{name}: {len(pairs)} rewrites, {same} keep the meaning", flush=True)

    if not (args.out / "reworded.parquet").exists():
        table = sentences(edits, args.reworded, args.seed).head(args.reworded)
        parts = []
        for place, (there, back) in enumerate(ROUTES):
            part = table.iloc[place :: len(ROUTES)].copy()
            foreign = translate(part.old.tolist(), args.models / there)
            parts.append(part.assign(new=translate(foreign, args.models / back), route=there))
        judge_and_save(pd.concat(parts, ignore_index=True), "reworded.parquet")

    if not (args.out / "substituted.parquet").exists():
        table = sentences(edits, args.substituted, args.seed + 1)
        table = table[table.old.map(is_substantive)].head(args.substituted).copy()
        new = substitute(table.old.tolist(), args.masked, args.seed)
        closest = table.assign(new=[pair[0] for pair in new], choice="closest")
        other = table.assign(new=[pair[1] for pair in new], choice="random")
        judge_and_save(
            pd.concat([closest, other]).dropna(subset=["new"]).drop_duplicates(["old", "new"]),
            "substituted.parquet",
        )


if __name__ == "__main__":
    main()
