"""Read the date a document claims for itself ("Last updated: 7 December 2026")."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date

from fineprint.segment import strip_markup

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            "january jan",
            "february feb",
            "march mar",
            "april apr",
            "may",
            "june jun",
            "july jul",
            "august aug",
            "september sept sep",
            "october oct",
            "november nov",
            "december dec",
        ),
        start=1,
    )
    for name in names.split()
}
_MONTH = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"((?:19|20)\d{2})"

_MONTH_DAY_YEAR = re.compile(rf"\b{_MONTH}\s+{_DAY},?\s+{_YEAR}\b", re.I)
_DAY_MONTH_YEAR = re.compile(rf"\b{_DAY}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}\b", re.I)
_MONTH_YEAR = re.compile(rf"\b{_MONTH},?\s+{_YEAR}\b", re.I)
_ISO = re.compile(r"\b((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_SLASHED = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.]((?:19|20)\d{2})\b")

_HAS_YEAR = re.compile(r"(?:19|20)\d{2}")

_CUE = re.compile(
    r"\b(?:last\s+(?:updated?|modified|revised?|changed?|revision|review(?:ed)?)|"
    r"(?:date\s+(?:of\s+)?)?(?:last\s+)?(?:updated|modified|revised|revision|modification)\b|"
    r"(?:date\s+of\s+)?last\s+(?:update|revision|modification)|"
    r"effective(?:\s+(?:date|as\s+of|from|on|starting|beginning))?|"
    r"in(?:to)?\s+effect\s+(?:as\s+of|from|since|on)|posted(?:\s+on)?|"
    r"published(?:\s+on)?|(?:valid|applicable|applies)\s+(?:from|as\s+of)|date(?:d)?)\b",
    re.I,
)
# On the line above the date, the cue has to end the line: "Last updated on" or "Effective date:".
_CUE_ABOVE = re.compile(_CUE.pattern + r"[^.!?]{0,25}$", re.I)

# "Version 3.0 | May 5, 2024". Only right before the date, because many pages list older versions.
_VERSION = re.compile(
    r"\bversions?(?:\s+date)?(?:\s+of\s+this\s+\w+)?\W{0,3}(?:v?\d+(?:\.\d+)*)?\W{0,4}$", re.I
)
# The date of a law, of a term that the text defines, or the last day of an older version.
_OTHER = re.compile(
    r"\b(?:means|act|law|regulation|directive)\b|\b(?:until|till|through|before|after)\s*$|"
    r"\b(?:older|previous|earlier|prior|archived|past)\s+versions?\W*$",
    re.I,
)
_RANGE = re.compile(r"[\s,]{1,2}(?:until|till|through)\b")
_LOG_ENTRY = re.compile(r"\s?[:\u2013-]\s+\w")  # "May 5, 2024: Added a section on cookies."
_LEADING = 120  # a second date in the same line only counts if it is among its first characters


def _build(year: str, month: int | str, day: str | int) -> date | None:
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def _first_date(text: str) -> tuple[date, int, int] | None:
    """Return the first date in the text, its start and its end. Month-only dates use day 1."""
    found: list[tuple[int, int, date]] = []
    if match := _MONTH_DAY_YEAR.search(text):
        month, day, year = match.groups()
        if value := _build(year, _MONTHS[month.lower()], day):
            found.append((*match.span(), value))
    if match := _DAY_MONTH_YEAR.search(text):
        day, month, year = match.groups()
        if value := _build(year, _MONTHS[month.lower()], day):
            found.append((*match.span(), value))
    if match := _ISO.search(text):
        year, month, day = match.groups()
        if value := _build(year, month, day):
            found.append((*match.span(), value))
    if match := _SLASHED.search(text):
        first, second, year = match.groups()
        # Day/month order is ambiguous. Any fixed reading works for "did the date change?".
        value = _build(year, first, second) or _build(year, second, first)
        if value:
            found.append((*match.span(), value))
    if not found and (match := _MONTH_YEAR.search(text)):
        month, year = match.groups()
        if value := _build(year, _MONTHS[month.lower()], 1):
            found.append((*match.span(), value))
    if not found:
        return None
    start, end, value = min(found)
    return value, start, end


def _own_dates(line: str, above: str) -> Iterator[date]:
    """Yield the dates in a line that are introduced as the date of the document itself."""
    position = 0
    while parsed := _first_date(line[position:]):
        value, start, end = parsed
        if position and position + start > _LEADING:
            return
        before = line[position : position + start][-60:]
        after = line[position + end :]
        lead = f"{above[-60:]} " if not position and start < 5 else ""
        at_start = not position and start < 5
        position += end
        if _OTHER.search(lead + before) or _RANGE.match(after):
            continue
        if at_start and _LOG_ENTRY.match(after):
            continue
        cue = _CUE.search(before) or _CUE_ABOVE.search(lead) or _VERSION.search(lead + before)
        trailing_cue = start < 5 and re.match(r"\W{0,3}\((?:last\s+)?(?:updated|effective)", after)
        if cue or trailing_cue:
            yield value


def stated_date(markdown: str, head_lines: int = 80, tail_lines: int = 25) -> date | None:
    """Find the document's own "last updated" or "effective" date near its top or bottom.

    A date only counts when a cue such as "Last updated" sits just before it or on the line above.
    When several qualify, the latest one is the current version's date.
    """
    lines = [line for line in markdown.split("\n") if re.search(r"\w", line)]
    head, tail = lines[:head_lines], lines[head_lines:][-tail_lines:]
    for region in (head, tail):
        if not any(_HAS_YEAR.search(line) for line in region):
            continue
        region = [strip_markup(line) for line in region]
        candidates = [
            value
            for above, line in zip(["", *region], region, strict=False)
            for value in _own_dates(line[:400], above)
        ]
        if candidates:
            return max(candidates)
    return None
