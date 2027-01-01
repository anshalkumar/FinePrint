"""Answer a question about a company's documents with the clauses that settle it.

An answer is never written by a model. It is one to three quotes, with a sentence in front that says
how sure the match is. If no clause is good enough, the answer says so and shows the nearest ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fineprint.matters import MATTERS, Judge, Matter, Ranker, Reading, shortlist
from fineprint.retrieval import Library, Passage, query_terms
from fineprint.segment import canonical

FOUND, NEAR, NOTHING = "found", "near", "nothing"
SURE = -2.5  # from here on, the cross-encoder's logit says that the clause answers the question
RELATED = -8.0  # below this, a clause is not worth showing at all
# Added to the score of a clause on a matter's shortlist, with and without a verdict.
VERDICT, KNOWN = 5.0, -1.0
QUOTES = 3
# "Do they give my data to the police" is about the police more than about sharing data.
TELLING = {"authorities", "ai", "security", "ownership"}


@dataclass(frozen=True, slots=True)
class Quote:
    passage: Passage
    reading: Reading | None
    score: float

    def as_dict(self) -> dict:
        clause = self.passage.clause
        return {
            "doc": self.passage.doc,
            "heading": clause.heading,
            "lead_in": clause.lead_in,
            "text": clause.text,
            "says": self.reading.says if self.reading else "",
            "level": self.reading.level if self.reading else "",
        }


@dataclass(frozen=True, slots=True)
class Answer:
    status: str  # FOUND, NEAR or NOTHING
    quotes: tuple[Quote, ...]
    matter: Matter | None = None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "why": self.matter.why if self.matter and self.status == FOUND else "",
            "quotes": [quote.as_dict() for quote in self.quotes],
        }


def matter_of(question: str) -> Matter | None:
    """The matter that a question is about, if it is one of the common ones."""
    found = [matter for matter in MATTERS if matter.asked.search(question)]
    return min(found, key=lambda matter: matter.name not in TELLING, default=None)


def _distinct(quotes: list[Quote]) -> tuple[Quote, ...]:
    """The best quotes, without those that repeat most words of a better one."""
    kept: list[tuple[Quote, set[str]]] = []
    for quote in quotes:
        words = set(canonical(quote.passage.clause.text).split())
        if all(len(words & other) < 0.7 * min(len(words), len(other)) for _, other in kept):
            kept.append((quote, words))
        if len(kept) == QUOTES:
            break
    return tuple(quote for quote, _ in kept)


def answer(library: Library, question: str, rank: Ranker, judge: Judge) -> Answer:
    """Search, read, and quote the clauses that answer the question."""
    question = " ".join(question.split())
    matter = matter_of(question)
    if not matter and not query_terms(question):
        return Answer(NOTHING, ())
    known = shortlist(library, matter, judge) if matter else []
    readings = {id(passage): reading for passage, reading in known}
    found = {id(passage): passage for passage in library.search(question, 30)}
    if matter and matter.skip:
        found = {
            place: passage
            for place, passage in found.items()
            if not matter.skip.search(passage.clause.display)
        }
    found |= {id(passage): passage for passage, _ in known}
    if not found:
        return Answer(NOTHING, ())
    own = np.asarray(rank([(question, passage.read) for passage in found.values()]))
    scores = dict(zip(found, own.tolist(), strict=True))
    if matter and known:
        # People ask briefly and in their own words. The matter's full question is easier to match.
        again = rank([(matter.question, passage.read) for passage, _ in known])
        for (passage, reading), score in zip(known, np.asarray(again).tolist(), strict=True):
            score = min(score, 6.0) + (VERDICT if reading else KNOWN)
            scores[id(passage)] = max(scores[id(passage)], score)
    quotes = sorted(
        (Quote(passage, readings.get(place), scores[place]) for place, passage in found.items()),
        key=lambda quote: -quote.score,
    )
    sure = [quote for quote in quotes if quote.score >= SURE]
    if sure:
        best = sure[0].score
        return Answer(FOUND, _distinct([q for q in sure if q.score >= best - 6]), matter)
    near = [quote for quote in quotes if quote.score >= RELATED]
    return Answer(NEAR, _distinct(near)[:2], matter) if near else Answer(NOTHING, ())
