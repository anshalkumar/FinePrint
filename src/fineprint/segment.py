"""Turn a Markdown legal document into a list of comparable clauses.

A raw text diff of these documents is mostly noise: tracking parameters inside links, renumbered
lists, reordered menus. Segmentation removes that noise before anything is compared. It keeps the
sentence text, the heading it sits under and, for list items, the sentence that introduces the list
("We collect the following:" gives "Biometric data" its meaning).
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

# Images and links, allowing one level of nested brackets and parentheses.
_IMAGE = re.compile(r"!\[[^\]]*\]\((?:[^()\s]|\([^()]*\))*(?:\s+\"[^\"]*\")?\)")
_LINK = re.compile(
    r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*<?(?:[^()\s]|\([^()]*\))*>?(?:\s+\"[^\"]*\")?\s*\)"
)
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
_BREAK = re.compile(r"<br\s*/?>", re.I)
_TAG = re.compile(r"</?[a-zA-Z][^>]{0,200}>")
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|<>~])")
_EMPHASIS = re.compile(r"(\*{1,3}|(?<![A-Za-z0-9])_{1,3}|_{1,3}(?![A-Za-z0-9]))")

_SETEXT = re.compile(r"^\s*(=+|-+)\s*$")
_ATX = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^(\s*)(?:[*+\-•·▪●○]|\d{1,3}[.)])\s+(.*)$")
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|\-]+\|?\s*$")

# "1.", "1.2.3", "(a)", "iv)", "Section 4.", "§ 5" at the start of a block.
_ENUMERATOR = re.compile(
    r"^\s*(?:(?:section|article|clause|part)\s+)?"
    r"(?:§\s*)?"
    r"(?:\(?\d{1,3}(?:\.\d{1,3}){0,4}[.):]?|\(?[a-zA-Z][.)]|\(?[ivxlcIVXLC]{1,6}[.)]|[•·▪●○–—-])"
    r"(?=\s)\s+"
    r"|^\s*\((?:\d{1,3}|[a-z]|[ivxlc]{1,6})\)\s*(?=[A-Z])",
    re.I,
)

_ABBREVIATIONS = (
    "e.g",
    "i.e",
    "etc",
    "inc",
    "ltd",
    "llc",
    "corp",
    "co",
    "no",
    "nos",
    "sec",
    "art",
    "para",
    "vs",
    "v",
    "mr",
    "mrs",
    "ms",
    "dr",
    "st",
    "u.s",
    "u.k",
    "u.s.a",
    "e.u",
    "d.c",
    "n.v",
    "b.v",
    "s.a",
    "s.l",
    "p.o",
    "a.m",
    "p.m",
    "approx",
    "dept",
    "est",
    "fig",
    "gov",
    "jr",
    "sr",
    "cf",
    "al",
    "ca",
    "calif",
    "del",
    "civ",
    "seq",
    "stat",
    "ch",
    "cir",
    "ave",
    "blvd",
    "rd",
    "ste",
)
_SENTENCE_END = re.compile(r"([.!?][\"'”’)\]]*)\s+(?=[\"'“‘(\[]?[A-Z0-9])")
_LAST_TOKEN = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")
_NOT_CANONICAL = re.compile(r"[^\w]+|_")

# Frequent English words that are not also frequent words in French, German, Dutch or Spanish.
_ENGLISH = frozenset(
    [
        "the",
        "of",
        "and",
        "to",
        "for",
        "you",
        "your",
        "our",
        "are",
        "be",
        "with",
        "by",
        "that",
        "this",
        "may",
        "not",
        "any",
        "from",
        "if",
        "have",
        "which",
        "us",
        "their",
        "such",
        "can",
        "other",
        "these",
        "shall",
        "must",
        "should",
        "would",
        "could",
        "they",
        "them",
        "its",
        "all",
        "when",
        "where",
        "who",
        "how",
        "what",
        "than",
        "then",
        "into",
        "about",
        "only",
        "also",
        "more",
        "through",
        "including",
        "without",
        "unless",
        "been",
        "being",
        "has",
        "had",
        "were",
        "does",
        "did",
    ]
)
_FUNCTION_WORDS = _ENGLISH | frozenset(
    [
        "in",
        "a",
        "or",
        "we",
        "is",
        "on",
        "as",
        "will",
        "at",
        "it",
        "an",
        "use",
        "do",
        "was",
        "might",
        "no",
        "under",
        "between",
        "within",
        "until",
        "so",
        "but",
        "i",
        "he",
        "she",
        "his",
        "her",
        "my",
        "me",
    ]
)


@dataclass(frozen=True, slots=True)
class Clause:
    """The smallest unit FinePrint compares: one sentence or one list item."""

    text: str
    heading: str
    lead_in: str  # the sentence that introduces the list this item belongs to, or ""
    key: str  # canonical form: equal keys mean equal wording

    @property
    def display(self) -> str:
        return f"{self.lead_in} {self.text}" if self.lead_in else self.text


def canonical(text: str) -> str:
    """Reduce text to lower-case words, so case, punctuation and spacing never count as edits."""
    folded = unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("'", "")
    return _NOT_CANONICAL.sub(" ", folded).strip()


def strip_markup(text: str) -> str:
    """Remove inline Markdown and HTML, keeping the visible words."""
    text = _IMAGE.sub(" ", text)
    previous = None
    while previous != text:  # links can wrap other links
        previous = text
        text = _LINK.sub(r"\1", text)
    text = _AUTOLINK.sub(r"\1", text)
    text = re.sub(r"(^|\|)\s*#{1,6}\s+", r"\1 ", text)  # headings inside table cells
    text = _BREAK.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _EMPHASIS.sub("", text) if "\\" not in text else _strip_escaped_emphasis(text)
    text = html.unescape(text)
    text = text.replace("\u200b", "").replace("\xad", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip()


def _strip_escaped_emphasis(text: str) -> str:
    placeholders: list[str] = []

    def protect(match: re.Match[str]) -> str:
        placeholders.append(match.group(1))
        return f"\x00{len(placeholders) - 1}\x00"

    protected = _ESCAPE.sub(protect, text)
    cleaned = _EMPHASIS.sub("", protected)
    return re.sub(r"\x00(\d+)\x00", lambda match: placeholders[int(match.group(1))], cleaned)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences without breaking on legal abbreviations."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end(1)
        candidate = text[start:end]
        if match.group(1).startswith("."):
            token = _LAST_TOKEN.search(candidate.rstrip("\"'”’)]"))
            if token:
                word = token.group(1).lower().rstrip(".")
                if word in _ABBREVIATIONS or (len(word) == 1 and word != "i"):
                    continue
            elif re.search(r"(?:^|\s)\(?\d{1,3}(?:\.\d+)*\.$", candidate) and len(candidate) < 12:
                continue  # an enumerator such as "3." or "10.2."
        sentences.append(candidate.strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def strip_enumerator(text: str) -> str:
    """Drop leading numbering such as "3.2" or "(b)" so that renumbering is not an edit."""
    stripped = _ENUMERATOR.sub("", text, count=1)
    return stripped if stripped else text


def is_prose(text: str) -> bool:
    """Tell an English sentence from a menu entry, an address line or another language."""
    words = [word.lower() for word in _WORD.findall(text)]
    if len(words) < 4:
        return False
    function_words = sum(word in _FUNCTION_WORDS for word in words)
    if len(words) < 8:
        ends_like_sentence = text[-1:] in ".;:!?"
        return function_words >= 2 or (function_words >= 1 and ends_like_sentence)
    if sum(word in _ENGLISH for word in words) / len(words) < 0.08:
        return False
    return function_words / len(words) >= 0.12


def is_foreign(text: str) -> bool:
    """Tell whether a text is long enough to judge and clearly not English."""
    words = [word.lower() for word in _WORD.findall(text)]
    if len(words) < 6:
        return bool(re.search(r"[\u0370-\u1fff\u3040-\u9fff\uac00-\ud7af]", text))
    return sum(word in _FUNCTION_WORDS for word in words) / len(words) < 0.06 and bool(
        re.search(r"[^\x00-\x7f“”‘’–—•·…©®™§]", text)
    )


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into ("heading" | "item" | "row" | "text", content) blocks."""
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []
    kind = "text"

    def flush() -> None:
        nonlocal paragraph, kind
        if paragraph:
            blocks.append((kind, " ".join(paragraph)))
        paragraph, kind = [], "text"

    for line in markdown.replace("\r", "").split("\n"):
        if not line.strip():
            flush()
            continue
        if _SETEXT.match(line):
            if paragraph and kind == "text":
                kind = "heading"
            flush()
            continue
        if atx := _ATX.match(line):
            flush()
            blocks.append(("heading", atx.group(1)))
            continue
        if line.lstrip().startswith("|"):
            flush()
            if not _TABLE_RULE.match(line):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                blocks.append(("row", " | ".join(cell for cell in cells if cell)))
            continue
        if item := _ITEM.match(line):
            flush()
            kind = "item"
            paragraph = [item.group(2)]
            continue
        paragraph.append(line.strip())
        if line.endswith("  "):  # a Markdown hard break starts a new visual line
            kept = kind
            flush()
            kind = kept
    flush()
    return blocks


@lru_cache(maxsize=65_536)
def _read_block(raw: str) -> tuple[str, bool, tuple[tuple[str, str, bool], ...], int]:
    """Clean one block. Cached, because consecutive versions share almost all their blocks.

    The last value votes on the document's language: +1 per long English sentence, -1 per other.
    """
    text = strip_enumerator(strip_markup(raw).strip("| "))
    sentences, vote = [], 0
    for sentence in split_sentences(text):
        sentence = strip_enumerator(sentence)
        if key := canonical(sentence):
            prose = is_prose(sentence)
            sentences.append((sentence, key, prose))
            if key.count(" ") >= 9:
                vote += 1 if prose else -1
    return text, is_prose(text), tuple(sentences), vote


def segment(markdown: str) -> list[Clause]:
    """Split a Markdown document into clauses, skipping navigation and other non-prose text.

    Returns nothing for a document that is mostly not in English.
    """
    clauses: list[Clause] = []
    heading = lead_in = ""
    votes = 0
    for kind, raw in _blocks(markdown):
        text, text_is_prose, sentences, vote = _read_block(raw)
        votes += vote
        if not text:
            continue
        if kind == "heading" or (kind == "text" and len(text) < 80 and not text_is_prose):
            heading, lead_in = text[:120], ""
            continue
        listed = bool(lead_in) and kind in ("item", "row")
        if not listed:
            lead_in = ""
        for sentence, key, prose in sentences:
            if prose or (listed and not is_foreign(sentence)):
                clauses.append(Clause(sentence, heading, lead_in if listed else "", key))
        if kind != "item" and text.endswith(":") and sentences:
            lead_in = sentences[-1][0]
    return clauses if votes >= 0 else []
