"""Clauses about training AI: how to spot them, and what to ask about each one."""

from __future__ import annotations

import re

# Each clause is checked against these four statements. More than one can be true.
STATEMENTS = {
    "permits": "The company may use people's content or data to train or improve AI.",
    "denies": "The company does not use people's content or data to train AI.",
    "choice": "People can opt in to or opt out of AI training.",
    "restricts": "You may not use the service or its content to train AI.",
}

_AI = (
    r"\b(?:AI|A\.I\.|artificial intelligence|machine[- ]learning|deep learning|LLMs?|"
    r"(?:large |generative |foundation(?:al)? |language )+models?|neural networks?)\b"
)
_MODEL = r"\b(?:models?|algorithms?|classifiers?|systems?|technolog(?:y|ies)|tools?|features?)\b"
_TRAIN = r"\b(?:train(?:s|ed|ing)?|fine[- ]?tun(?:e|ed|ing)|re-?train(?:s|ed|ing)?)\b"
_BUILD = r"\b(?:improv\w+|develop\w*|enhanc\w+|build\w*|creat\w+|teach\w*|test\w*|validat\w+)\b"
_PATTERNS = (
    re.compile(rf"{_TRAIN}.*{_AI}|{_AI}.*{_TRAIN}", re.I | re.S),
    re.compile(rf"{_TRAIN}[^.;]{{0,80}}{_MODEL}|{_MODEL}[^.;]{{0,60}}{_TRAIN}", re.I | re.S),
    re.compile(rf"{_BUILD}[^.;]{{0,80}}{_AI}|{_AI}[^.;]{{0,80}}{_BUILD}", re.I | re.S),
)
_HINT = re.compile(r"train|tun(?:e|ing)|\bAI\b|artificial|learning|\bLLM|model|neural", re.I)
_AI_ACRONYM = re.compile(r"\bai\b")  # "ai" in lower case is usually part of a name or a typo
_LONGEST = 2500  # characters


def with_lead_in(text: str, lead_in: str = "") -> str:
    """The clause, after the end of the sentence that introduces it."""
    return " | ".join(part for part in (" ".join(lead_in.split()[-20:]), text) if part)


def may_be_about_training(text: str, lead_in: str = "") -> bool:
    """Is this worth reading? Wide on purpose: a model or a person decides what a clause says."""
    if not _HINT.search(text) and not _HINT.search(lead_in):
        return False
    whole = _AI_ACRONYM.sub(" ", f"{lead_in} {text}")
    return len(whole) < _LONGEST and any(pattern.search(whole) for pattern in _PATTERNS)
