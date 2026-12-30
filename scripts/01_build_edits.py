"""Build the edit corpus: every durable clause-level change in every tracked document."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from fineprint.align import align
from fineprint.dates import stated_date
from fineprint.history import BlobReader, Version, group_by_document, iter_versions
from fineprint.segment import segment
from fineprint.timeline import State, durable_steps, usable

COLLECTIONS = (
    "contrib",
    "pga",
    "genai",
    "genai-eu",
    "dating",
    "vlopses-us",
    "user-rights",
    "kenya",
)

_readers: dict[str, BlobReader] = {}


def _process(task: tuple[str, str, list[Version]]) -> tuple[dict, list[dict]]:
    repo, doc_id, timeline = task
    if repo not in _readers:
        _readers[repo] = BlobReader(Path(repo))
    reader = _readers[repo]

    states, raw_blobs, raw_changes = [], set(), 0
    for version in timeline:
        text = reader.read(version.blob)
        raw_blobs.add(version.blob)
        states.append(
            State(
                version.commit,
                version.timestamp,
                version.kind == "technical",
                segment(text),
                stated_date(text),
            )
        )
        raw_changes += version.kind == "change"
    good = usable(states)
    steps = durable_steps(good)

    first = timeline[0]
    base = {
        "doc_id": doc_id,
        "collection": first.collection,
        "service": first.service,
        "doc_type": first.doc_type,
    }
    rows = []
    for number, step in enumerate(steps):
        for position, edit in enumerate(align(step.removed, step.added)):
            identity = f"{doc_id}|{step.after.commit}|{position}|{edit.old_text}|{edit.new_text}"
            rows.append(
                base
                | {
                    "edit_id": hashlib.sha1(identity.encode()).hexdigest()[:16],
                    "step": number,
                    "commit_old": step.before.commit,
                    "commit_new": step.after.commit,
                    "time_old": step.before.timestamp,
                    "time_new": step.after.timestamp,
                    "stated_old": step.before.stated,
                    "stated_new": step.after.stated,
                    "technical": step.after.technical,
                    "provisional": step.provisional,
                    "kind": edit.kind,
                    "similarity": round(edit.similarity, 4),
                    "heading": edit.heading,
                    "lead_in": edit.lead_in,
                    "old": edit.old_text,
                    "new": edit.new_text,
                }
            )
    summary = base | {
        "versions": len(timeline),
        "recorded_changes": raw_changes,
        "usable_versions": len(good),
        "durable_steps": len(steps),
        "edits": len(rows),
        "first_time": timeline[0].timestamp,
        "last_time": timeline[-1].timestamp,
        "clauses_first": len(good[0].clauses) if good else 0,
        "clauses_last": len(good[-1].clauses) if good else 0,
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="folder with *-versions.git")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tasks = []
    for collection in COLLECTIONS:
        repo = args.archive / f"{collection}-versions.git"
        if not repo.exists():
            print(f"skipping {collection}: {repo} not found")
            continue
        documents = group_by_document(iter_versions(repo, collection))
        tasks += [(str(repo), doc_id, timeline) for doc_id, timeline in documents.items()]
    tasks.sort(key=lambda task: -len(task[2]))  # longest first keeps the workers balanced

    summaries, rows = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for summary, edits in pool.map(_process, tasks, chunksize=1):
            summaries.append(summary)
            rows += edits

    documents, edits = pd.DataFrame(summaries), pd.DataFrame(rows)
    documents.to_parquet(args.out / "documents.parquet", index=False)
    edits.to_parquet(args.out / "edits.parquet", index=False)
    print(documents[["versions", "recorded_changes", "durable_steps", "edits"]].sum())
    print(Counter(edits["kind"]), "technical:", int(edits["technical"].sum()))


if __name__ == "__main__":
    main()
