"""The cross-encoder that matches questions with clauses. It is downloaded once, when first needed.

It is ms-marco-MiniLM-L6-v2, used as it comes: 22.7 million parameters, trained on web searches. It
shares its vocabulary with FinePrint's own model, so one tokenizer file serves both.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

from fineprint.answers import Answer, answer
from fineprint.matters import Finding, ai_judge, find_matters
from fineprint.retrieval import Library
from fineprint.scorer import MODEL_FOLDER, Network, default_scorer

# A fixed revision, checked against its hash.
URL = (
    "https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/"
    "a09144355adeed5f58c8ed011d209bf8ee5a1fec/onnx/model_int8.onnx"
)
SHA256 = "a13ec391ca99f49886694e12d3e800521f36d4267d7d448c34421c541a2baf50"
MAX_LENGTH = 256


def download() -> Path:
    """The model file, from the cache if it is there. FINEPRINT_CACHE moves the cache."""
    folder = Path(os.environ.get("FINEPRINT_CACHE") or Path.home() / ".cache" / "fineprint")
    path = folder / f"answers-{SHA256[:12]}.onnx"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as reply:
            content = reply.read()
        found = hashlib.sha256(content).hexdigest()
        if found != SHA256:
            raise RuntimeError(f"{URL} has the hash {found}, not {SHA256}.")
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(content)
        part.replace(path)
    return path


@lru_cache(maxsize=1)
def default_ranker() -> Network:
    return Network(download(), MODEL_FOLDER / "tokenizer.json", MAX_LENGTH)


def ask(documents: list[tuple[str, str]], question: str) -> Answer:
    """Answer a question with quotes from documents, given as (document type, text)."""
    return answer(Library(documents), question, default_ranker(), ai_judge(default_scorer()))


def matters(documents: list[tuple[str, str]]) -> list[Finding]:
    """What the documents say about the things that matter to most people."""
    return find_matters(Library(documents), default_ranker(), ai_judge(default_scorer()))
