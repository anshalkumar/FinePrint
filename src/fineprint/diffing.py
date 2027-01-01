"""Word-level diffs between two versions of a clause."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

_TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")

Operation = Literal["same", "del", "ins"]


@dataclass(frozen=True, slots=True)
class Span:
    """A run of text that was kept, deleted or inserted."""

    op: Operation
    text: str


def _tokens(text: str) -> tuple[list[str], list[str]]:
    """Return comparison keys and the original pieces with their trailing spaces."""
    matches = list(_TOKEN.finditer(text))
    pieces = [
        text[match.start() : (matches[i + 1].start() if i + 1 < len(matches) else len(text))]
        for i, match in enumerate(matches)
    ]
    return [match.group().lower().replace("’", "'") for match in matches], pieces


def word_diff(old: str, new: str) -> list[Span]:
    """Diff two texts word by word, ignoring case."""
    old_keys, old_pieces = _tokens(old)
    new_keys, new_pieces = _tokens(new)
    spans: list[Span] = []
    matcher = SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            spans.append(Span("same", "".join(new_pieces[b0:b1])))
            continue
        if a1 > a0:
            spans.append(Span("del", "".join(old_pieces[a0:a1])))
        if b1 > b0:
            spans.append(Span("ins", "".join(new_pieces[b0:b1])))
    return _absorb_islands(spans)


def _absorb_islands(spans: list[Span], limit: int = 1) -> list[Span]:
    """Merge changes separated only by a lone short word, so diffs read as phrases."""
    result: list[Span] = []
    index = 0
    while index < len(spans):
        span = spans[index]
        is_island = (
            span.op == "same"
            and 0 < index < len(spans) - 1
            and len(_TOKEN.findall(span.text)) <= limit
            and spans[index - 1].op != "same"
            and spans[index + 1].op != "same"
        )
        if is_island:
            result += [Span("del", span.text), Span("ins", span.text)]
        else:
            result.append(span)
        index += 1

    merged: list[Span] = []
    pending = {"del": "", "ins": ""}

    def flush() -> None:
        for op in ("del", "ins"):
            if pending[op]:
                merged.append(Span(op, pending[op]))
                pending[op] = ""

    for span in result:
        if span.op == "same":
            flush()
            merged.append(span)
        else:
            pending[span.op] += span.text
    flush()
    return merged


def gap_after(spans: list[Span], index: int) -> str:
    """The space between a span and the next one, so that no space lands before a comma."""
    if index + 1 == len(spans):
        return ""
    span, after = spans[index], spans[index + 1]
    if span.text[-1:].isspace() or "same" not in (span.op, after.op):
        return " "
    return " " if span.text[-1:].isalnum() and after.text[:1].isalnum() else ""


def shorten(spans: list[Span], limit: int) -> list[list[str]]:
    """Trim long runs so the page stays small. Changed words keep more room than unchanged ones."""
    result = []
    for place, span in enumerate(spans):
        words = span.text.split()
        room = limit if span.op == "same" else 3 * limit
        if len(words) > room:
            half = room // 2
            if span.op != "same" or place == len(spans) - 1:
                words = [*words[:room], "…"]
            elif place == 0:
                words = ["…", *words[-room:]]
            else:
                words = [*words[:half], "…", *words[-half:]]
        result.append([span.op, " ".join(words) + gap_after(spans, place)])
    return result


def render(spans: list[Span], context: int | None = None) -> str:
    """Render a diff as text: [-deleted-]{+inserted+}. `context` trims long unchanged runs."""
    parts = []
    for index, span in enumerate(spans):
        text = span.text.strip()
        words = text.split(" ")
        if span.op == "del":
            text = f"[-{text}-]"
        elif span.op == "ins":
            text = f"{{+{text}+}}"
        elif context is not None and len(words) > 2 * context + 3:
            head = " ".join(words[:context]) if index else ""
            tail = " ".join(words[-context:]) if index < len(spans) - 1 else ""
            text = f"{head} … {tail}"
        parts.append(text + gap_after(spans, index))
    return re.sub(r"\s+", " ", "".join(parts)).strip()
