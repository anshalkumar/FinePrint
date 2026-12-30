"""Turn the scored archive into findings: capture noise, silent updates and AI training clauses.

    python scripts/12_analyse.py --data data --archive DIR --out results/findings.json

`--archive` is the folder with the Open Terms Archive repositories. It is needed once more to check
whether a page changed its date a little later than its text.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from fineprint.ai_clauses import STATEMENTS, with_lead_in
from fineprint.dates import stated_date
from fineprint.groups import company_of, owner_of
from fineprint.history import BlobReader, Version, group_by_document, iter_versions
from fineprint.outputs import MATERIAL
from fineprint.scorer import Scorer
from fineprint.segment import canonical
from fineprint.timeline import DAY

ANNOTATIONS = Path(__file__).resolve().parents[1] / "data" / "annotations"
SURE = 0.9  # an update counts as silent only if one of its edits scores this high
GRACE = 30  # days: a date this close to a change, before or after it, may well mean that change
BRIEF = 90  # days
MAIN_TYPES = ("Privacy Policy", "Terms of Service")
SIZES = (("Only 1 edit", 1, 1), ("2 to 10 edits", 2, 10), ("More than 10 edits", 11, 10**9))
# The AI timeline: first and last month, and until when a document must at least have been updated.
START, END, ACTIVE_UNTIL = "2022-01-01", "2026-12-01", "2026-06-01"


def stamp(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").timestamp())


def without_twins(updates: pd.DataFrame, documents: pd.DataFrame) -> pd.DataFrame:
    """Drop updates that another collection recorded too.

    Some documents are tracked by two collections. The one with the longer history is kept, and the
    other one only counts for the time that the first does not cover.
    """
    span = documents.assign(length=documents.last_time - documents.first_time)
    span = span.sort_values("length", ascending=False)
    best = span.drop_duplicates(["service", "doc_type"]).set_index(["service", "doc_type"])
    keys = pd.MultiIndex.from_frame(updates[["service", "doc_type"]])
    main = best.loc[keys]
    covered = (updates.time_new.to_numpy() >= main.first_time.to_numpy()) & (
        updates.time_new.to_numpy() <= main.last_time.to_numpy()
    )
    return updates[(updates.doc_id.to_numpy() == main.doc_id.to_numpy()) | ~covered]


def is_switch(edits: pd.DataFrame) -> np.ndarray:
    """Mark edits that look like a switch between two recorded variants of a page.

    Some pages were recorded in turns in two variants, for example for two countries. A switch from
    one to the other looks like an update, but nobody wrote anything new. The signs are a text that
    was there before, a text that returns later, and a text that was there for less than BRIEF days.
    """
    old, new = (
        pd.MultiIndex.from_arrays([edits.doc_id, edits[side].map(canonical)])
        for side in ("old", "new")
    )
    time = edits.time_new.to_numpy()
    has_old, has_new = edits.old.to_numpy() != "", edits.new.to_numpy() != ""
    removed = pd.Series(time[has_old], old[has_old]).groupby(level=[0, 1])
    last_added = pd.Series(time[has_new], new[has_new]).groupby(level=[0, 1]).max()
    was_there = removed.min().reindex(new).to_numpy() < time
    returns = last_added.reindex(old).to_numpy() > time
    lasts = removed.max().reindex(new).to_numpy() - time
    lasted = time - last_added.reindex(old).to_numpy()
    soon_gone, soon_removed = ((days > 0) & (days < BRIEF * DAY) for days in (lasts, lasted))
    return ((was_there | soon_gone) & has_new) | ((returns | soon_removed) & has_old)


def make_updates(edits: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One row per lasting update of a document."""
    sure = edits.material >= SURE
    edits = edits.assign(
        is_material=edits.material >= threshold, is_sure=sure, is_switch=sure & edits.switch
    )
    return (
        edits.groupby(["doc_id", "step"], sort=False)
        .agg(
            service=("service", "first"),
            doc_type=("doc_type", "first"),
            collection=("collection", "first"),
            commit_new=("commit_new", "first"),
            time_old=("time_old", "first"),
            time_new=("time_new", "first"),
            stated_old=("stated_old", "first"),
            stated_new=("stated_new", "first"),
            provisional=("provisional", "first"),
            edits=("kind", "size"),
            material=("is_material", "sum"),
            sure=("is_sure", "sum"),
            switches=("is_switch", "sum"),
            labelled=("labelled", "any"),
        )
        .reset_index()
    )


# --------------------------------------------------------------------------------------------
# Updates that changed the meaning while the date on the page stayed the same
# --------------------------------------------------------------------------------------------


def later_dates(updates: pd.DataFrame, archive: Path) -> list:
    """The date on the page GRACE days after each update (or at the last version before that)."""
    result = pd.Series([None] * len(updates), index=updates.index, dtype=object)
    for collection, group in updates.groupby("collection"):
        repo = archive / f"{collection}-versions.git"
        timelines: dict[str, list[Version]] = group_by_document(iter_versions(repo, collection))
        with BlobReader(repo) as reader:
            for index, row in zip(group.index, group.itertuples(), strict=True):
                timeline = timelines[row.doc_id]
                times = [version.timestamp for version in timeline]
                place = bisect.bisect_right(times, row.time_new + GRACE * DAY) - 1
                result[index] = stated_date(reader.read(timeline[place].blob))
    return result.tolist()


def with_dates(updates: pd.DataFrame) -> pd.DataFrame:
    """Updates that changed the meaning, on pages that show a date before and after.

    That they did is either the model's sure judgement or the label of one of their edits.
    """
    return updates[
        ((updates.sure > 0) | updates.labelled)
        & (updates.switches <= updates.sure / 2)
        & (updates.edits <= updates.clauses / 2)  # else it may be another page altogether
        & updates.stated_old.notna()
        & updates.stated_new.notna()
        & ~updates.provisional
    ]


def mark_silent(updates: pd.DataFrame) -> pd.DataFrame:
    """An update is silent if the page kept a date that is clearly older than the change."""
    # A page that lost its date in the meantime cannot be judged.
    updates = updates[updates.stated_later.notna()]
    stated = pd.to_datetime(updates.stated_new)
    age = (pd.to_datetime(updates.time_new, unit="s") - stated).dt.days
    # "June 2024" is read as June 1. It can mean any day of that month.
    age -= np.where(stated.dt.day == 1, 30, 0)
    kept = (updates.stated_old == updates.stated_new) & (updates.stated_new == updates.stated_later)
    return updates.assign(silent=kept & (age > GRACE))


def share(table: pd.DataFrame, column: str, seed: int = 0) -> dict:
    """A share with an interval that resamples whole companies."""
    companies = table.service.map(owner_of).to_numpy()
    values = table[column].to_numpy(dtype=float)
    _, codes = np.unique(companies, return_inverse=True)
    totals, hits = np.bincount(codes), np.bincount(codes, weights=values)
    picks = np.random.default_rng(seed).integers(0, len(totals), (2000, len(totals)))
    draws = hits[picks].sum(1) / totals[picks].sum(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "value": round(float(values.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "updates": len(table),
        "companies": len(totals),
    }


# --------------------------------------------------------------------------------------------
# AI training clauses over time
# --------------------------------------------------------------------------------------------


# Words that decide what a clause about AI says. Two clauses only count as copies if these agree.
_SIGNALS = re.compile(
    r"\b(not|never|no|without|unless|except|only|opt\w*|consent|choose|choice|settings?|disable|"
    r"train\w*|improv\w*|develop\w*|prohibit\w*|may|must|will|ai|machine)\b"
)


def with_labels(clauses: pd.DataFrame, read: pd.DataFrame) -> pd.DataFrame:
    """Give every clause the labels that were written for it. An unread clause gets `read=False`.

    A near copy of a clause that was read (from another document of the same company, or with a typo
    fixed) was not read again. It takes the labels of the original if both have the same signal
    words and are at least 90% the same.
    """

    def keys(table: pd.DataFrame) -> list[str]:
        return [
            canonical(f"{lead_in} {text}")
            for lead_in, text in zip(table.lead_in.fillna(""), table.text, strict=True)
        ]

    names = list(STATEMENTS)
    labels = {key: row for key, row in zip(keys(read), read[names].to_numpy(bool), strict=True)}
    owners = dict(zip(keys(read), read.company, strict=True))
    by_company: dict[str, list[str]] = {}
    for key, company in owners.items():
        by_company.setdefault(company, []).append(key)
    signals = {key: sorted(_SIGNALS.findall(key.lower())) for key in labels}

    found = []
    for key, company in zip(keys(clauses), clauses.service.map(company_of), strict=True):
        if key not in labels:
            mine = sorted(_SIGNALS.findall(key.lower()))
            copies = [
                (fuzz.ratio(key, other), other)
                for other in by_company.get(company, [])
                if signals[other] == mine
            ]
            closeness, original = max(copies, default=(0, None))
            labels[key] = labels[original] if closeness >= 90 else None
            signals[key] = mine
        found.append(labels[key])
    nothing = np.zeros(len(names), dtype=bool)
    table = np.array([nothing if row is None else row for row in found])
    was_read = [row is not None for row in found]
    return clauses.assign(read=was_read, **dict(zip(names, table.T, strict=True)))


def adoption(
    clauses: pd.DataFrame, spans: pd.DataFrame, start: str, end: str, active_until: str
) -> dict:
    """Share of a fixed panel of companies with each kind of clause, on the first of every month.

    The panel holds every company with a document that was already recorded at `start` and still got
    new versions after `active_until`, so companies cannot enter or leave halfway.
    """
    panel = spans[(spans.start <= stamp(start)) & (spans.end >= stamp(active_until))]
    clauses = clauses[clauses.doc_id.isin(set(panel.doc_id))]
    companies = panel.service.map(owner_of)
    owner = clauses.service.map(owner_of).to_numpy()
    since, until = clauses.from_time.to_numpy(), clauses.to_time.fillna(np.inf).to_numpy()
    months = pd.date_range(start, end, freq="MS")
    result = {
        "companies": int(companies.nunique()),
        "documents": len(panel),
        "clauses": int(clauses.text.nunique()),
        "clauses_not_read": int((~clauses.read).sum()),
        "months": [month.strftime("%Y-%m") for month in months],
    }
    kinds = {name: clauses[name].to_numpy() for name in STATEMENTS}
    kinds["any"] = np.logical_or.reduce(list(kinds.values()))
    for name, has in kinds.items():
        counts = []
        for month in months:
            now = month.tz_localize("UTC").timestamp()
            live = has & (since <= now) & (until > now)
            counts.append(len(set(owner[live])))
        result[name] = [round(count / result["companies"], 4) for count in counts]
    return result


def quotes(
    clauses: pd.DataFrame, spans: pd.DataFrame, start: str, end: str, scorer: Scorer
) -> dict[str, list[dict]]:
    """For every company in the panel: one clause of each kind that was in force at `end`.

    So that a reader can check the shares above. It is the clause that the model finds clearest,
    among those that are short and make sense without the sentence above them, if there are any.
    """
    panel = spans[(spans.start <= stamp(start)) & (spans.end >= stamp(ACTIVE_UNTIL))]
    clauses = clauses[clauses.doc_id.isin(set(panel.doc_id))].fillna({"lead_in": ""})
    clauses = clauses.assign(owner=clauses.service.map(owner_of))
    live = clauses[(clauses.from_time <= stamp(end)) & ~(clauses.to_time <= stamp(end))]
    clear = scorer.read_ai([with_lead_in(row.text, row.lead_in) for row in live.itertuples()])
    alone = (live.lead_in == "") & live.text.str.len().between(60, 420)
    live = live.assign(alone=alone & ~live.text.str.contains("|", regex=False))
    result = {}
    for column, name in enumerate(STATEMENTS):
        since = clauses[clauses[name]].groupby("owner").from_time.min()
        found = live.assign(clear=clear[:, column])[live[name]]
        found = found.sort_values(["alone", "clear"], ascending=False).drop_duplicates("owner")
        result[name] = [
            {
                "service": row.service,
                "doc_type": row.doc_type,
                "since": pd.Timestamp(since[row.owner], unit="s").strftime("%Y-%m"),
                "lead_in": row.lead_in,
                "text": " ".join(row.text.split()),
            }
            for row in found.sort_values(
                "service", key=lambda names: names.str.lower()
            ).itertuples()
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scorer = Scorer()
    limits = scorer.thresholds
    documents = pd.read_parquet(args.data / "documents.parquet")
    edits = pd.read_parquet(args.data / "edits.parquet")
    edits["switch"] = is_switch(edits)
    labels = pd.read_json(ANNOTATIONS / "edits.jsonl", lines=True)
    edits["labelled"] = edits.edit_id.isin(labels.edit_id[labels.material == 1])
    edits = edits.merge(pd.read_parquet(args.data / "edit_scores.parquet"), on="edit_id")
    rewritten = edits[edits.kind == "modified"]
    updates = make_updates(edits, limits[MATERIAL])
    size = documents.set_index("doc_id")[["clauses_first", "clauses_last"]].max(axis=1)
    updates["clauses"] = updates.doc_id.map(size)
    unique = without_twins(updates, documents)
    findings = {
        "corpus": {
            "documents": len(documents),
            "services": int(documents.service.nunique()),
            "companies": int(documents.service.map(owner_of).nunique()),
            "versions": int(documents.versions.sum()),
            "recorded_changes": int(documents.recorded_changes.sum()),
            "lasting_updates": int(documents.durable_steps.sum()),
            "updates_with_new_meaning": int((updates.material > 0).sum()),
            "edits": len(edits),
            "edits_with_new_meaning": int((edits.material >= limits[MATERIAL]).sum()),
            "rewritten_clauses": len(rewritten),
            "rewritten_with_new_meaning": int((rewritten.material >= limits[MATERIAL]).sum()),
        }
    }

    dated = with_dates(unique)
    dated = mark_silent(dated.assign(stated_later=later_dates(dated, args.archive)))
    by_label = share(dated[dated.labelled], "silent")
    dated = dated[dated.sure > 0]
    dated.to_parquet(args.data / "dated_updates.parquet")
    findings["silent"] = {
        "all": share(dated, "silent"),
        # The same share without the model: only updates where a labelled edit changed the meaning.
        "by_label": by_label,
        "by_type": {kind: share(dated[dated.doc_type == kind], "silent") for kind in MAIN_TYPES},
        "by_size": {
            name: share(dated[dated.edits.between(low, high)], "silent")
            for name, low, high in SIZES
        },
        "by_year": {
            int(year): share(group, "silent")
            for year, group in dated.groupby(pd.to_datetime(dated.time_new, unit="s").dt.year)
            if len(group) >= 100
        },
    }

    clauses = pd.read_parquet(args.data / "ai_clauses.parquet")
    read = pd.read_json(ANNOTATIONS / "ai_clauses.jsonl", lines=True)
    clauses = with_labels(clauses, read)
    spans = pd.read_parquet(args.data / "document_spans.parquet")
    findings["ai"] = {
        "panel": adoption(clauses, spans, START, END, ACTIVE_UNTIL),
        # The same count without asking for recent versions: a document that stopped changing is
        # carried forward as it was. The truth lies between the two.
        "wide_panel": adoption(clauses, spans, START, END, START),
        "quotes": quotes(clauses, spans, START, END, scorer),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(findings, indent=1), encoding="utf-8")
    print(json.dumps(findings["corpus"], indent=1))
    print(json.dumps(findings["silent"], indent=1))
    for name in ("panel", "wide_panel"):
        panel = findings["ai"][name]
        shares = {kind: (panel[kind][0], panel[kind][-1]) for kind in panel if kind in LABELS}
        print(name, panel["companies"], "companies", shares)


LABELS = ("permits", "denies", "choice", "restricts", "any")

if __name__ == "__main__":
    main()
