"""Compare two versions of a legal document and put the edits that matter first."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from fineprint.align import align
from fineprint.dates import stated_date
from fineprint.diffing import Span, gap_after, word_diff
from fineprint.encoding import EditText
from fineprint.outputs import MATERIAL, POSSIBLE
from fineprint.scorer import Reader, default_scorer
from fineprint.segment import segment

AI_NOTES = {
    "permits": "Allows AI training",
    "denies": "Rules out AI training",
    "choice": "Offers a choice about AI training",
    "restricts": "Forbids others to train AI on it",
}


@dataclass(frozen=True, slots=True)
class ScoredEdit:
    """One edit with the model's reading of it."""

    kind: str  # "modified", "added" or "removed"
    heading: str
    lead_in: str
    old: str
    new: str
    material: float  # probability that the edit changes a right, duty, limit or data practice
    topics: tuple[str, ...]
    ai: tuple[str, ...]  # what the clause says about AI training: any of AI_NOTES

    @property
    def spans(self) -> list[Span]:
        if self.kind == "modified":
            return word_diff(self.old, self.new)
        return [Span("ins", self.new)] if self.new else [Span("del", self.old)]

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "heading": self.heading,
            "lead_in": self.lead_in,
            "old": self.old,
            "new": self.new,
            "material": round(self.material, 4),
            "topics": list(self.topics),
            "ai": list(self.ai),
            "spans": [
                [span.op, span.text.strip() + gap_after(self.spans, place)]
                for place, span in enumerate(self.spans)
            ],
        }


@dataclass(slots=True)
class Report:
    """Every edit between two versions, most important first."""

    edits: list[ScoredEdit]
    threshold: float  # from here on, an edit changes the meaning
    threshold_possible: float  # from here on, it might
    clauses_old: int
    clauses_new: int
    stated_old: date | None = None
    stated_new: date | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def material(self) -> list[ScoredEdit]:
        return [edit for edit in self.edits if edit.material >= self.threshold]

    @property
    def possible(self) -> list[ScoredEdit]:
        """Edits that the model is less sure about. They might change the meaning."""
        limits = self.threshold_possible, self.threshold
        return [edit for edit in self.edits if limits[0] <= edit.material < limits[1]]

    @property
    def silent(self) -> bool:
        """The meaning changed, but the document still shows the same date."""
        return (
            bool(self.material)
            and self.stated_old is not None
            and (self.stated_old == self.stated_new)
        )

    def as_dict(self) -> dict:
        return {
            "clauses_old": self.clauses_old,
            "clauses_new": self.clauses_new,
            "edits_total": len(self.edits),
            "edits_material": len(self.material),
            "edits_possible": len(self.possible),
            "threshold": self.threshold,
            "threshold_possible": self.threshold_possible,
            "stated_old": self.stated_old.isoformat() if self.stated_old else None,
            "stated_new": self.stated_new.isoformat() if self.stated_new else None,
            "silent": self.silent,
            "notes": self.notes,
            "edits": [edit.as_dict() for edit in self.edits],
        }


def score_edits(edits: list[EditText], scorer: Reader) -> list[ScoredEdit]:
    """Attach the model's scores to edits, keeping their order."""
    if not edits:
        return []
    scores, limits = scorer(edits), scorer.thresholds
    topics = [name for name in scorer.outputs if name.startswith("topic:")]
    result = []
    for index, edit in enumerate(edits):
        ranked = sorted(topics, key=lambda name, at=index: -scores[name][at])
        result.append(
            ScoredEdit(
                kind="modified" if edit.old and edit.new else "added" if edit.new else "removed",
                heading=edit.heading,
                lead_in=edit.lead_in,
                old=edit.old,
                new=edit.new,
                material=float(scores[MATERIAL][index]),
                topics=tuple(
                    name.removeprefix("topic:")
                    for name in ranked[:3]
                    if scores[name][index] >= limits.get(name, 0.5)
                ),
                ai=tuple(
                    name for name in AI_NOTES if scores[f"ai:{name}"][index] >= limits[f"ai:{name}"]
                ),
            )
        )
    return result


@dataclass(frozen=True, slots=True)
class Draft:
    """The edits between two versions, before the model has read them."""

    edits: list[EditText]
    clauses_old: int
    clauses_new: int
    stated_old: date | None
    stated_new: date | None
    notes: list[str]

    def report(self, scorer: Reader) -> Report:
        return Report(
            edits=sorted(score_edits(self.edits, scorer), key=lambda edit: -edit.material),
            threshold=scorer.thresholds[MATERIAL],
            threshold_possible=scorer.thresholds[POSSIBLE],
            clauses_old=self.clauses_old,
            clauses_new=self.clauses_new,
            stated_old=self.stated_old,
            stated_new=self.stated_new,
            notes=self.notes,
        )


def find_edits(old: str, new: str, doc_type: str = "") -> Draft:
    """Everything that `compare` does before it needs the model."""
    before, after = segment(old), segment(new)
    known_old, known_new = {c.key for c in before}, {c.key for c in after}
    removed = [clause for clause in before if clause.key not in known_new]
    added = [clause for clause in after if clause.key not in known_old]
    edits = [
        EditText(edit.old_text, edit.new_text, doc_type, edit.heading, edit.lead_in)
        for edit in align(removed, added)
    ]
    notes = []
    for name, text, clauses in (("old", old, before), ("new", new, after)):
        if text.strip() and not clauses:
            notes.append(f"No English clauses were found in the {name} version.")
    return Draft(
        edits=edits,
        clauses_old=len(before),
        clauses_new=len(after),
        stated_old=stated_date(old),
        stated_new=stated_date(new),
        notes=notes,
    )


def compare(old: str, new: str, doc_type: str = "", scorer: Reader | None = None) -> Report:
    """Diff two Markdown or plain-text versions of a document by meaning."""
    return find_edits(old, new, doc_type).report(scorer or default_scorer())
