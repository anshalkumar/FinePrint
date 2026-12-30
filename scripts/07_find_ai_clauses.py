"""Find every clause that talks about AI and training, and when it entered or left a document.

The filter is wide on purpose. A classifier (or a person) decides later what a clause really says.

    python scripts/07_find_ai_clauses.py --archive DIR --out data/ai_clauses.parquet
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from fineprint.ai_clauses import may_be_about_training
from fineprint.history import BlobReader, Version, group_by_document, iter_versions
from fineprint.segment import Clause, segment
from fineprint.timeline import DAY, State, presence, usable

COLLECTIONS = ("contrib", "pga", "genai", "genai-eu", "dating", "vlopses-us", "user-rights")

_readers: dict[str, BlobReader] = {}


def _process(task: tuple[str, str, list[Version]]) -> tuple[dict, list[dict]]:
    repo, doc_id, timeline = task
    if repo not in _readers:
        _readers[repo] = BlobReader(Path(repo))
    states = [
        State(v.commit, v.timestamp, v.kind == "technical", segment(_readers[repo].read(v.blob)))
        for v in timeline
    ]
    states = usable(states)
    first = timeline[0]
    base = {
        "doc_id": doc_id,
        "collection": first.collection,
        "service": first.service,
        "doc_type": first.doc_type,
    }
    if not states:
        return base | {"start": None, "end": None}, []
    times = [state.timestamp for state in states]
    found: dict[str, tuple[Clause, set[int]]] = {}
    rejected: set[str] = set()
    for index, state in enumerate(states):
        for clause in state.clauses:
            if clause.key in found:
                found[clause.key][1].add(index)
            elif clause.key not in rejected:
                if may_be_about_training(clause.text, clause.lead_in):
                    found[clause.key] = (clause, {index})
                else:
                    rejected.add(clause.key)
    rows = []
    for clause, seen in found.values():
        present = presence([index in seen for index in range(len(states))], times)
        index = 0
        while index < len(present):
            if not present[index]:
                index += 1
                continue
            end = index
            while end < len(present) and present[end]:
                end += 1
            rows.append(
                base
                | {
                    "text": clause.text,
                    "heading": clause.heading,
                    "lead_in": clause.lead_in,
                    "from_time": times[index],
                    "to_time": times[end] if end < len(times) else None,
                    "from_start": index == 0,
                    "commit": states[index].commit,
                }
            )
            index = end
    return base | {"start": times[0], "end": times[-1]}, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--archive", type=Path, required=True, help="folder with *-versions.git")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    tasks = []
    for collection in COLLECTIONS:
        repo = args.archive / f"{collection}-versions.git"
        documents = group_by_document(iter_versions(repo, collection))
        tasks += [(str(repo), doc_id, timeline) for doc_id, timeline in documents.items()]
    tasks.sort(key=lambda task: -len(task[2]))

    spans, rows = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for span, clauses in pool.map(_process, tasks, chunksize=1):
            spans.append(span)
            rows += clauses
    clauses = pd.DataFrame(rows)
    clauses.to_parquet(args.out, index=False)
    pd.DataFrame(spans).to_parquet(args.out.with_name("document_spans.parquet"), index=False)
    lasting = clauses.to_time.isna().sum()
    print(
        f"{len(clauses)} clause spells in {clauses.doc_id.nunique()} documents, {lasting} current"
    )
    print(f"longest gap allowed: 45 days, shortest spell: 14 days, one day = {DAY} s")


if __name__ == "__main__":
    main()
