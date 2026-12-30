"""A small, dependency-light training loop for sentence classifiers on a CPU or GPU."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fineprint.encoding import MARKERS

Text = str | tuple[str, str]  # one text, or a pair for models trained on sentence pairs


@dataclass(slots=True)
class Example:
    text: Text
    target: Sequence[float]  # one value per output; NaN means "no label for this output"
    weight: float = 1.0


@dataclass(slots=True)
class Settings:
    epochs: float = 4
    batch: int = 16
    learning_rate: float = 3e-5
    head_rate: float = 3e-4
    warmup: float = 0.1
    weight_decay: float = 0.01
    max_length: int = 192
    seed: int = 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load(name: str, outputs: int = 1, inline: bool = False):
    """Load an encoder. It keeps its classification head if that has the right size.

    `inline` is for models that read the diff inline: it makes each diff marker a single token.
    """
    options = {"num_labels": outputs, "ignore_mismatched_sizes": True, "dtype": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(name)
    if inline:
        # The markers are in the vocabulary, but without this "[unused1]" is cut into four pieces.
        tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    model = AutoModelForSequenceClassification.from_pretrained(name, **options)
    model.config.problem_type = "multi_label_classification"
    if len(tokenizer) > model.config.vocab_size:
        raise ValueError(f"{name} has no reserved tokens for the diff markers {MARKERS}")
    return tokenizer, model


def load_entailment(name: str):
    """Load an entailment model for text pairs and turn its answer around.

    Its new single output starts as "the later text does not follow from the earlier one", which is
    already a fair guess at "the meaning changed".
    """
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32)
    labels = {label.lower(): place for place, label in model.config.id2label.items()}
    entails = labels.pop("entailment")
    others, trained = list(labels.values()), model.classifier
    output = nn.Linear(trained.in_features, 1)
    with torch.no_grad():
        output.weight[0] = trained.weight[others].mean(0) - trained.weight[entails]
        output.bias[0] = trained.bias[others].mean() - trained.bias[entails]
    model.classifier = output
    model.num_labels = model.config.num_labels = 1
    model.config.problem_type = "multi_label_classification"
    return tokenizer, model


def _tokenize(tokenizer, texts: Sequence[Text], max_length: int) -> list[dict[str, list[int]]]:
    """Token ids for every text and, where the model tells the two texts of a pair apart, types."""
    if texts and isinstance(texts[0], tuple):
        first, second = (list(side) for side in zip(*texts, strict=True))
        table = tokenizer(first, second, truncation=True, max_length=max_length)
    else:
        table = tokenizer(list(texts), truncation=True, max_length=max_length)
    names = [name for name in ("input_ids", "token_type_ids") if name in table]
    return [{name: table[name][row] for name in names} for row in range(len(texts))]


def _batches(lengths: Sequence[int], size: int, generator: random.Random) -> list[list[int]]:
    """Shuffle, then group similar lengths together so little time is spent on padding."""
    order = list(range(len(lengths)))
    generator.shuffle(order)
    window = size * 32
    batches = []
    for start in range(0, len(order), window):
        chunk = sorted(order[start : start + window], key=lambda index: lengths[index])
        batches += [chunk[i : i + size] for i in range(0, len(chunk), size)]
    generator.shuffle(batches)
    return batches


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy that skips outputs without a label."""
    known = ~torch.isnan(targets)
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, torch.nan_to_num(targets), reduction="none"
    )
    scaled = losses * known * weights[:, None]
    return scaled.sum() / (known * weights[:, None]).sum().clamp(min=1e-6)


def fit(tokenizer, model, examples: Sequence[Example], settings: Settings, log=None) -> None:
    """Train in place."""
    seed_everything(settings.seed)
    generator = random.Random(settings.seed)
    device = next(model.parameters()).device
    encoded = _tokenize(tokenizer, [example.text for example in examples], settings.max_length)
    lengths = [len(item["input_ids"]) for item in encoded]
    targets = torch.tensor([list(example.target) for example in examples], dtype=torch.float32)
    weights = torch.tensor([example.weight for example in examples], dtype=torch.float32)

    head, body, plain = [], [], []
    for name, parameter in model.named_parameters():
        if "classifier" in name or "pooler" in name:
            head.append(parameter)
        elif parameter.ndim < 2:
            plain.append(parameter)
        else:
            body.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": body, "lr": settings.learning_rate, "weight_decay": settings.weight_decay},
            {"params": plain, "lr": settings.learning_rate, "weight_decay": 0.0},
            {"params": head, "lr": settings.head_rate, "weight_decay": settings.weight_decay},
        ]
    )
    per_epoch = math.ceil(len(examples) / settings.batch)
    total = max(1, round(settings.epochs * per_epoch))
    warm = max(1, round(settings.warmup * total))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warm, max(0.0, (total - step) / max(1, total - warm))),
    )
    model.train()
    step, running = 0, 0.0
    while step < total:
        for batch in _batches(lengths, settings.batch, generator):
            inputs = tokenizer.pad([encoded[i] for i in batch], return_tensors="pt")
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model(**{key: value.to(device) for key, value in inputs.items()}).logits
            loss = masked_bce(logits.float(), targets[batch].to(device), weights[batch].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running += loss.item()
            if log and step % 100 == 0:
                log(f"step {step}/{total} loss {running / 100:.4f}")
                running = 0.0
            if step >= total:
                break
    model.eval()


@torch.no_grad()
def predict(
    tokenizer, model, texts: Sequence[Text], batch: int = 64, max_length: int = 192
) -> np.ndarray:
    """Return sigmoid scores with shape (texts, outputs)."""
    model.eval()
    device = next(model.parameters()).device
    encoded = _tokenize(tokenizer, texts, max_length)
    order = sorted(range(len(texts)), key=lambda index: len(encoded[index]["input_ids"]))
    scores: np.ndarray | None = None
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        inputs = tokenizer.pad([encoded[i] for i in chosen], return_tensors="pt")
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(**{key: value.to(device) for key, value in inputs.items()}).logits
        values = torch.sigmoid(logits.float()).cpu().numpy()
        if scores is None:
            scores = np.zeros((len(texts), values.shape[1]), dtype=np.float32)
        scores[chosen] = values
    return scores if scores is not None else np.zeros((0, 1), dtype=np.float32)
