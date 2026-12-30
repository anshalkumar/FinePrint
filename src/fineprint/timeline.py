"""Remove capture noise from a document's history.

Scraped histories flicker. A page is served in another language for a day, a menu is reordered on
every request, a block fails to load and comes back. Comparing neighbouring versions directly turns
each flicker into two false edits. Instead, every clause gets a presence timeline, and that timeline
is smoothed the way a binary image is cleaned:

* closing: a clause that vanishes and returns within `gap_days` never left;
* opening: a clause that shows up for less than `spell_days` was never really there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from fineprint.segment import Clause

DAY = 86_400


@dataclass(slots=True)
class State:
    """The segmented content of one recorded version."""

    commit: str
    timestamp: int
    technical: bool
    clauses: list[Clause]
    stated: date | None = None


@dataclass(slots=True)
class Step:
    """The clauses that durably left and entered the document at one version."""

    before: State
    after: State
    removed: list[Clause] = field(default_factory=list)
    added: list[Clause] = field(default_factory=list)
    provisional: bool = False  # too recent to know whether the change will last


def usable(states: Sequence[State], floor: int = 5, share: float = 0.35) -> list[State]:
    """Drop captures that are clearly not the document: other languages, errors, empty pages."""
    kept: list[State] = []
    for index, state in enumerate(states):
        size = len(state.clauses)
        if size < floor:
            continue
        neighbours = [len(other.clauses) for other in states[max(0, index - 5) : index + 6]]
        typical = sorted(neighbours)[len(neighbours) // 2]
        if size < share * typical:
            continue
        kept.append(state)
    return kept


def _smooth(present: list[bool], times: Sequence[int], gap: int, spell: int) -> list[bool]:
    """Close short gaps, then remove short spells, in one clause's presence timeline."""
    result = present[:]
    count = len(result)
    index = 0
    while index < count:  # closing
        if result[index]:
            index += 1
            continue
        end = index
        while end < count and not result[end]:
            end += 1
        if index > 0 and end < count and times[end] - times[index] < gap:
            result[index:end] = [True] * (end - index)
        index = end
    index = 0
    while index < count:  # opening
        if not result[index]:
            index += 1
            continue
        end = index
        while end < count and result[end]:
            end += 1
        if index > 0 and end < count and times[end] - times[index] < spell:
            result[index:end] = [False] * (end - index)
        index = end
    return result


def presence(
    present: list[bool], times: Sequence[int], gap_days: float = 45, spell_days: float = 14
) -> list[bool]:
    """Clean one clause's presence timeline with the default gap and spell."""
    return _smooth(present, times, int(gap_days * DAY), int(spell_days * DAY))


def durable_steps(
    states: Sequence[State], gap_days: float = 45, spell_days: float = 14
) -> list[Step]:
    """Return only the version-to-version changes that lasted."""
    if len(states) < 2:
        return []
    times = [state.timestamp for state in states]
    where: dict[str, dict[int, Clause]] = {}
    for index, state in enumerate(states):
        for clause in state.clauses:
            where.setdefault(clause.key, {}).setdefault(index, clause)

    steps = [Step(states[index - 1], states[index]) for index in range(1, len(states))]
    gap, spell = int(gap_days * DAY), int(spell_days * DAY)
    for seen in where.values():
        if len(seen) == len(states):
            continue
        present = _smooth([index in seen for index in range(len(states))], times, gap, spell)
        for index in range(1, len(states)):
            if present[index] == present[index - 1]:
                continue
            nearest = min(seen, key=lambda position, at=index: abs(position - at))
            target = steps[index - 1].added if present[index] else steps[index - 1].removed
            target.append(seen[nearest])

    horizon = times[-1] - spell
    result = []
    for step in steps:
        if step.added or step.removed:
            step.provisional = step.after.timestamp > horizon
            order = {clause.key: place for place, clause in enumerate(step.after.clauses)}
            step.added.sort(key=lambda clause, rank=order: rank.get(clause.key, len(rank)))
            order = {clause.key: place for place, clause in enumerate(step.before.clauses)}
            step.removed.sort(key=lambda clause, rank=order: rank.get(clause.key, len(rank)))
            result.append(step)
    return result
