"""Turn an edit into the text a model reads.

A small model given two near-identical paragraphs has to find the difference before it can judge
it. We do that part for it: the changed words are marked, and long unchanged stretches are trimmed.

The model that ships started as an entailment model, so it reads an edit as a pair of texts
(`encode_pair`). One of its teachers is a legal BERT that reads a single text with the diff written
inline (`encode_inline`).
"""

from __future__ import annotations

from dataclasses import dataclass

from fineprint.diffing import Span, word_diff

# Reserved tokens that every BERT vocabulary ships with, so no embedding has to be added.
DEL_OPEN, DEL_CLOSE = "[unused1]", "[unused2]"
INS_OPEN, INS_CLOSE = "[unused3]", "[unused4]"
MARKERS = (DEL_OPEN, DEL_CLOSE, INS_OPEN, INS_CLOSE)


@dataclass(frozen=True, slots=True)
class EditText:
    """The parts of an edit that a model may look at."""

    old: str
    new: str
    doc_type: str = ""
    heading: str = ""
    lead_in: str = ""


def _clip(words: list[str], limit: int) -> str:
    return " ".join(words[:limit])


def _trim(spans: list[Span], context: int) -> list[Span]:
    """Shorten unchanged runs to `context` words next to each change."""
    trimmed = []
    for index, span in enumerate(spans):
        words = span.text.split()
        first, last = index == 0, index == len(spans) - 1
        if span.op != "same" or (first and last):
            text = " ".join(words)
        elif first:
            text = " ".join(words) if len(words) <= context else "... " + _tail(words, context)
        elif last:
            text = " ".join(words) if len(words) <= context else _clip(words, context) + " ..."
        elif len(words) <= 2 * context:
            text = " ".join(words)
        else:
            text = f"{_clip(words, context)} ... {_tail(words, context)}"
        trimmed.append(Span(span.op, text))
    return trimmed


def _tail(words: list[str], limit: int) -> str:
    return " ".join(words[-limit:])


def _header(edit: EditText) -> list[str]:
    """Where the edit sits: document type, section heading and the sentence above a list."""
    header = [part for part in (edit.doc_type, _clip(edit.heading.split(), 8)) if part]
    if edit.lead_in:
        header.append(_tail(edit.lead_in.split(), 20))
    return header


def encode_pair(edit: EditText, context: int = 24) -> tuple[str, str]:
    """Render an edit as two texts, old and new, with < > around the words that differ."""
    if edit.old and edit.new:
        spans = _trim(word_diff(edit.old, edit.new), context)
        old, new = (
            " ".join(
                span.text if span.op == "same" else f"< {span.text} >"
                for span in spans
                if span.op in ("same", side)
            )
            for side in ("del", "ins")
        )
    else:
        old, new = edit.old or "(no such clause)", edit.new or "(clause removed)"
    return " | ".join([*_header(edit), old]), new


def encode_inline(edit: EditText, context: int = 24) -> str:
    """Render an edit as one text with markers around deleted and inserted words."""
    if edit.old and edit.new:
        spans = _trim(word_diff(edit.old, edit.new), context)
    elif edit.new:
        spans = [Span("ins", edit.new)]
    else:
        spans = [Span("del", edit.old)]
    pieces = []
    for span in spans:
        if span.op == "del":
            pieces.append(f"{DEL_OPEN} {span.text} {DEL_CLOSE}")
        elif span.op == "ins":
            pieces.append(f"{INS_OPEN} {span.text} {INS_CLOSE}")
        else:
            pieces.append(span.text)
    return " | ".join([*_header(edit), " ".join(pieces)])
