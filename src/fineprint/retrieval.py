"""Find the clauses of a document that answer a question.

Two steps. A word search that knows the vocabulary of legal texts picks a few dozen clauses, and a
small cross-encoder reads each of them together with the question. Nothing is generated: an answer
is always a quote, and a question without a good enough quote gets no answer.

The network runs outside this module, so that the same code works natively and in the web page.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from fineprint.segment import Clause, segment

_WORD = re.compile(r"[a-z0-9]+")

# Words that carry no information about what a question is about.
_IDLE_WORDS = (
    "a about all am an and any are as at be been being but by can could did do does doing for from "
    "get gets getting give go had happen happens has have how i if in into is it its just let like "
    "may me might much must my need of on or our please policy say says shall should so some tell "
    "term terms than that the their them then there these they thing things this those to up us "
    "use was we were what when where which who whom whose why will with would you your yours "
    "company app service services allowed allow able know want really ever actually"
)

# How people ask, and how the same thing is written in a contract. One line per idea. A question
# that uses a word of a line also searches for the others, at a lower weight.
_IDEAS = tuple(
    tuple(line.split())
    for line in """
    sell selling sold sale share shared sharing disclose third parties partners advertisers
    money refund refunds refundable reimburse reimbursement credit prorated unused
    cancel cancellation cancelling unsubscribe terminate end renew renewal auto-renew subscription
    price prices pricing cost costs fee fees charge charges payment billing
    ban banned suspend suspended suspension terminate termination disable deactivate restrict kick
    sue lawsuit court courts arbitration arbitrate dispute disputes claim claims class action jury
    train training ai artificial intelligence machine learning models generative
    delete deletion erase erasure remove removal close
    keep kept retain retention store stored long period
    old age minor minors children child kids kid parent parental guardian teen years thirteen
    own owner ownership owns license licence rights content royalty-free worldwide
    photos pictures images videos posts uploads upload content materials
    track tracking cookies cookie pixels beacons
    location gps geolocation whereabouts
    hacked hack breach breached security secure safeguards protect unauthorized
    change changes changed modify modified update updated amend revise notice notify
    responsible liable liability damages loss losses compensation compensate
    police government law enforcement subpoena legal authorities
    ads advertising advertisements advertisers personalized targeted interest-based marketing
    listen listening microphone voice audio recordings record
    read messages message communications chats private
    email emails contact newsletters opt-out promotional
    password credentials login account security
    die dies death deceased dead
    scrape scraping crawl bots automated robots spiders
    law governing governed jurisdiction laws state country
    collect collects collected gather information personal data
    transfer transferred countries international abroad overseas
    copy download export portability access
    vpn proxy circumvent
    resell commercial business
    freeze frozen hold limit withhold reserve funds balance
    buy sold acquired merger acquisition bankruptcy
    """.strip().splitlines()
)


def _stem(word: str) -> str:
    """Strip the commonest endings, so that "refunds" finds "refund". Crude but predictable."""
    for ending in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def stems(text: str) -> list[str]:
    return [_stem(word) for word in _WORD.findall(text.lower().replace("’", "'"))]


_EXPANSIONS: dict[str, set[str]] = {}
for _line in _IDEAS:
    _forms = {form for _word in _line for form in stems(_word)}
    for _form in _forms:
        _EXPANSIONS.setdefault(_form, set()).update(_forms - {_form})
_IDLE_STEMS = frozenset(_stem(word) for word in _IDLE_WORDS.split())


def query_terms(question: str) -> dict[str, float]:
    """The words to search for, with weights: 1 for the reader's own, less for related ones."""
    own = [word for word in stems(question) if word not in _IDLE_STEMS and len(word) > 1]
    weights = {word: 1.0 for word in own}
    for word in own:
        for related in _EXPANSIONS.get(word, ()):
            weights.setdefault(related, 0.35)
    return weights


@dataclass(frozen=True, slots=True)
class Passage:
    """One clause of one document, as it is searched and quoted."""

    doc: str  # the document's type, such as "Privacy Policy"
    clause: Clause

    @property
    def searched(self) -> str:
        return f"{self.clause.heading} {self.clause.display}"

    @property
    def read(self) -> str:
        """What the cross-encoder sees. Long lead-ins are cut at the front."""
        lead = " ".join(self.clause.lead_in.split()[-30:])
        return " ".join(part for part in (self.clause.heading[:80], lead, self.clause.text) if part)


class Library:
    """A company's documents, ready to be searched (BM25)."""

    def __init__(self, documents: Sequence[tuple[str, str]]) -> None:
        """`documents` holds pairs of document type and text."""
        self.passages: list[Passage] = []
        seen = set()
        for kind, text in documents:
            for clause in segment(text):
                if clause.key not in seen:
                    seen.add(clause.key)
                    self.passages.append(Passage(kind, clause))
        self._counts = [Counter(stems(passage.searched)) for passage in self.passages]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._mean = sum(self._lengths) / max(1, len(self._lengths))
        self._seen_in = Counter(word for counts in self._counts for word in counts)

    def search(self, question: str, limit: int | None = 40) -> list[Passage]:
        """The passages that share the most telling words with the question, best first."""
        total, scores = len(self.passages), []
        weights = {
            word: weight * math.log(1 + (total - seen + 0.5) / (seen + 0.5))
            for word, weight in query_terms(question).items()
            if (seen := self._seen_in.get(word, 0))
        }
        for place, counts in enumerate(self._counts):
            slack = 1.2 * (0.4 + 0.6 * self._lengths[place] / self._mean)
            score = sum(
                weight * counts[word] * 2.2 / (counts[word] + slack)
                for word, weight in weights.items()
                if word in counts
            )
            if score > 0:
                scores.append((-score, place))
        return [self.passages[place] for _, place in sorted(scores)[:limit]]
