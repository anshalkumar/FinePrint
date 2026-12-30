"""Turn the trained models into the small files that ship with the package.

* converts the pair model to ONNX and stores its weights as 8-bit integers, except in one sensitive
  layer
* picks a decision threshold per output on the dev companies (and on the validation part of the
  public data sets), never on test data
* checks that the small file still gives the same answers, and times both

    python scripts/09_export.py --runs runs --out src/fineprint/model
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fineprint.ai_clauses import STATEMENTS, with_lead_in
from fineprint.encoding import EditText, encode_pair
from fineprint.evaluation import (
    average_precision,
    best_threshold,
    cut_for_recall,
    f1,
    macro_f1,
)
from fineprint.outputs import AI, MATERIAL, POSSIBLE
from fineprint.scorer import Scorer
from fineprint.training import predict

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data" / "annotations"
MAX_LENGTH = 256
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class LogitsOnly(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.model(**dict(zip(INPUTS, inputs, strict=True))).logits


def export(model: nn.Module, target: Path) -> None:
    ids = torch.ones((2, 16), dtype=torch.long)
    torch.onnx.export(
        LogitsOnly(model).eval(),
        (ids, torch.ones_like(ids), torch.zeros_like(ids)),
        str(target),
        input_names=list(INPUTS),
        output_names=["logits"],
        dynamic_axes={
            "logits": {0: "batch"},
            **{name: {0: "batch", 1: "tokens"} for name in INPUTS},
        },
        opset_version=17,
        dynamo=False,
    )


def shrink(full: Path, folder: Path, pairs: list[tuple[str, str]], wanted: np.ndarray) -> str:
    """Store the weights as 8-bit integers, except in the one layer that suffers most from it.

    A few hidden units can take huge values. They stretch the 8-bit range of the layer that reads
    them until everything else in it is rounded away. So this leaves out each feed-forward output
    layer in turn, and keeps the file whose scores stay closest to `wanted`.
    """
    nodes = [
        node.name
        for node in onnx.load(str(full)).graph.node
        if node.op_type == "MatMul" and re.search(r"layer\.\d+/output/dense", node.name)
    ]
    best, best_shift = "", np.inf
    with tempfile.TemporaryDirectory() as attempt:
        for name in ("tokenizer.json", "config.json", "tags.npz"):
            shutil.copy(folder / name, attempt)
        for node in nodes:
            candidate = Path(attempt) / "model.onnx"
            quantize_dynamic(
                str(full),
                str(candidate),
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=[node],
            )
            shift = np.abs(Scorer(Path(attempt)).score_pairs(pairs) - wanted).mean()
            if shift < best_shift:
                best, best_shift = node, shift
                shutil.copy(candidate, folder / "model.onnx")
    return best


def encoded(rows: pd.DataFrame) -> list[tuple[str, str]]:
    return [
        encode_pair(EditText(row.old, row.new, row.doc_type, row.heading, row.lead_in))
        for row in rows.itertuples()
    ]


def dev_ai_clauses() -> tuple[list[str], np.ndarray]:
    clauses = pd.read_json(ANNOTATIONS / "ai_clauses.jsonl", lines=True).fillna("")
    clauses = clauses[clauses.split == "dev"]
    texts = [with_lead_in(row.text, row.lead_in) for row in clauses.itertuples()]
    return texts, clauses[list(STATEMENTS)].to_numpy()


def choose_shares(scorer: Scorer) -> dict[str, float]:
    """How much the pair model counts next to the word model: not at all, half, or alone."""
    texts, labels = dev_ai_clauses()
    quality = {}
    for share in (0.5, 0.0, 1.0):  # half comes first, so it wins ties
        scorer.config["model_share"] = dict.fromkeys(AI, share)
        scores = scorer.read_ai(texts)
        quality[share] = [average_precision(labels[:, k], scores[:, k]) for k in range(len(AI))]
    return {name: max(quality, key=lambda s, k=k: quality[s][k]) for k, name in enumerate(AI)}


def choose_thresholds(scorer: Scorer, args) -> dict[str, float]:
    """One cut-off per output. An output with too few examples to choose from keeps 0.5.

    Edits get a second, lower cut-off. An edit between the two might change the meaning.
    """

    def choose(labels: np.ndarray, scores: np.ndarray) -> float:
        return best_threshold(labels, scores, f1) if labels.sum() >= 10 else 0.5

    edits = pd.read_json(ANNOTATIONS / "edits.jsonl", lines=True)
    edits = edits[edits.split == "dev"]
    scores = scorer.score_pairs(encoded(edits))
    labels = edits.material.to_numpy()
    thresholds = {
        MATERIAL: best_threshold(labels, scores, macro_f1),
        POSSIBLE: cut_for_recall(labels, scores),
    }

    texts, labels = dev_ai_clauses()
    scores = scorer.read_ai(texts)
    for column, name in enumerate(AI):
        thresholds[name] = choose(labels[:, column], scores[:, column])

    for group, folder, column in (
        ("terms", args.unfair_tos, "labels"),
        ("privacy", args.opp115, "label"),
    ):
        if group not in scorer.taggers:
            continue
        table = pd.read_parquet(folder / "validation.parquet")
        scores = scorer.taggers[group](table.text.tolist())
        for place, name in enumerate(scorer.taggers[group].labels):
            labels = np.array([place in found for found in table[column]], dtype=int)
            thresholds[name] = choose(labels, scores[:, place])
    return {name: round(float(np.clip(value, 0.05, 0.95)), 4) for name, value in thresholds.items()}


def milliseconds(score, pairs: list[tuple[str, str]]) -> float:
    """Median time for one edit at a time, after a warm-up."""
    times = []
    for pair in pairs[:120]:
        started = time.perf_counter()
        score([pair])
        times.append(1000 * (time.perf_counter() - started))
    return float(np.median(times[20:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "src" / "fineprint" / "model")
    parser.add_argument("--unfair-tos", type=Path, default=ROOT / "data" / "unfair_tos")
    parser.add_argument("--opp115", type=Path, default=ROOT / "data" / "opp115")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "export.json")
    args = parser.parse_args()

    source = args.runs / "student"
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source, dtype=torch.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.runs / "tags.npz", args.out)
    with tempfile.TemporaryDirectory() as folder:
        tokenizer.save_pretrained(folder)
        shutil.copy(Path(folder) / "tokenizer.json", args.out)
    config = {"name": "fineprint-tiny", "max_length": MAX_LENGTH, "thresholds": {}}
    settings = args.out / "config.json"
    settings.write_text(json.dumps(config, indent=1), encoding="utf-8")

    edits = pd.read_json(ANNOTATIONS / "edits.jsonl", lines=True)
    edits = edits[edits.split == "dev"]
    pairs, labels = encoded(edits), edits.material.to_numpy()
    before = predict(tokenizer, model, pairs, max_length=MAX_LENGTH)[:, 0]
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / "full.onnx"
        export(model, full)
        kept = shrink(full, args.out, pairs, before)
    scorer = Scorer(args.out)
    after = scorer.score_pairs(pairs)
    config["model_share"] = scorer.config["model_share"] = choose_shares(scorer)
    config["thresholds"] = choose_thresholds(scorer, args)
    settings.write_text(json.dumps(config, indent=1), encoding="utf-8")

    torch.set_num_threads(1)
    report = {
        "size_mb": round((args.out / "model.onnx").stat().st_size / 1e6, 1),
        "tags_mb": round((args.out / "tags.npz").stat().st_size / 1e6, 1),
        "size_before_mb": round(sum(p.numel() for p in model.parameters()) * 4 / 1e6, 1),
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "dev_average_precision_before": round(average_precision(labels, before), 4),
        "dev_average_precision_after": round(average_precision(labels, after), 4),
        "layer_kept_in_full_precision": kept,
        "mean_score_shift": round(float(np.abs(before - after).mean()), 4),
        "ms_per_edit_one_core": round(milliseconds(Scorer(args.out, 1).score_pairs, pairs), 2),
        "ms_per_edit_one_core_before": round(
            milliseconds(lambda pair: predict(tokenizer, model, pair), pairs), 2
        ),
        "model_share": config["model_share"],
        "thresholds": config["thresholds"],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
