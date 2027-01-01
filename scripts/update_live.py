"""Read the current terms of every tracked company and write the data behind "Look up a company".

    python scripts/update_live.py --out dist/live

Open Terms Archive records the pages several times a day. This script takes the latest version of
each terms of service and privacy policy, finds the clauses that matter, and compares each text with
the one from 30 days earlier. It starts from nothing each time and keeps no state. The website runs
it every day (.github/workflows/site.yml).

* index.json: every company, its documents, and where the page can fetch their latest text
* companies/<name>.json: what the documents say about the things that matter
* changes.json: the documents whose meaning changed in the last 30 days
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fineprint.diffing import shorten
from fineprint.engine import Report, compare
from fineprint.history import BlobReader, Version, commit_kind, group_by_document, iter_versions
from fineprint.matters import ai_judge, find_matters
from fineprint.ranker import default_ranker
from fineprint.retrieval import Library
from fineprint.scorer import default_scorer

GITHUB = "https://github.com/OpenTermsArchive"
# If two collections record the same document, the first one that is still alive is used.
COLLECTIONS = (
    "pga",
    "genai",
    "vlopses-us",
    "contrib",
    "dating",
    "user-rights",
    "genai-eu",
    "kenya",
)
TYPES = ("Terms of Service", "Privacy Policy")
DAYS = 30
ALIVE = 365  # days; a page without any change for longer may have stopped being recorded
FEWEST_CLAUSES = 8  # fewer than this is a failed recording, not a policy
SHOWN = 5  # edits per change
WORDS = 26
FEWEST_COMPANIES = 200  # a smaller result means that something is broken, so nothing is published


@dataclass(frozen=True, slots=True)
class Document:
    service: str
    doc_type: str
    collection: str
    blob: str
    text: str


def git(*arguments: str) -> str:
    done = subprocess.run(["git", *arguments], capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(f"git {' '.join(arguments)}: {done.stderr.strip()}")
    return done.stdout


def fetch(collection: str, archive: Path, since: str) -> None:
    """Recent versions in full, and the messages of all commits for the dates."""
    versions = f"{GITHUB}/{collection}-versions.git"
    recent, log = archive / f"{collection}.git", archive / f"{collection}-log.git"
    if not recent.exists():
        try:
            git("clone", "-q", "--bare", f"--shallow-since={since}", versions, str(recent))
        except RuntimeError:  # git refuses if nothing was recorded since then
            git("clone", "-q", "--bare", "--depth=1", versions, str(recent))
    if not log.exists():
        git("clone", "-q", "--bare", "--filter=tree:0", versions, str(log))
    rules = archive / f"{collection}-declarations"
    if not rules.exists():
        try:  # only needed for the links to the original pages
            git("-c", "credential.helper=", "clone", "-q", "--depth=1",
                f"{GITHUB}/{collection}-declarations.git", str(rules))  # fmt: skip
        except RuntimeError as error:
            print(f"No links for {collection}: {error}")


def current(archive: Path) -> dict[tuple[str, str], list[Document]]:
    """The latest text of each document, from every collection that has it."""
    found: dict[tuple[str, str], list[Document]] = defaultdict(list)
    for collection in COLLECTIONS:
        repo = archive / f"{collection}.git"
        listing = git("-C", str(repo), "-c", "core.quotepath=off", "ls-tree", "-r", "HEAD")
        with BlobReader(repo) as blobs:
            for line in listing.splitlines():
                meta, path = line.split("\t", 1)
                service, _, name = path.partition("/")
                doc_type = name.removesuffix(".md")
                if doc_type in TYPES and name.endswith(".md"):
                    blob = meta.split()[2]
                    found[service, doc_type].append(
                        Document(service, doc_type, collection, blob, blobs.read(blob))
                    )
    return found


def change_dates(archive: Path, collection: str) -> dict[str, str]:
    """The day of the last recorded change, by "<service> <type>"."""
    dates: dict[str, str] = {}
    log = git("-C", str(archive / f"{collection}-log.git"), "log", "--format=%at%x09%s")
    for line in log.splitlines():
        stamp, subject = line.split("\t", 1)
        if commit_kind(subject) == "change":
            name = re.sub(r"^(?:Record new changes of|Update) ", "", subject)
            dates.setdefault(name, day(int(stamp)))
    return dates


def links(archive: Path, collection: str) -> dict[tuple[str, str], str]:
    """The address of the original page of each document."""
    found = {}
    for path in (archive / f"{collection}-declarations" / "declarations").glob("*.json"):
        if path.name.endswith((".history.json", ".filters.json")):
            continue
        rules = json.loads(path.read_text(encoding="utf-8"))
        for doc_type, rule in rules.get("terms", rules.get("documents", {})).items():
            parts = [rule, *rule.get("combine", [])]
            address = next((part["fetch"] for part in parts if "fetch" in part), "")
            if address.startswith(("https://", "http://")):
                found[path.stem, doc_type] = address
    return found


def day(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%d")


def slug(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-") or "company"


def edit_card(edit) -> dict:
    return {
        "kind": edit.kind,
        "heading": edit.heading,
        "lead_in": " ".join(edit.lead_in.split()[-WORDS:]),
        "spans": shorten(edit.spans, WORDS),
        "material": round(edit.material, 3),
        "topics": list(edit.topics[:2]),
        "ai": list(edit.ai),
    }


def recent_change(
    versions: list[Version], blobs: BlobReader, start: float, doc_type: str
) -> tuple[Version, Report] | None:
    """What is different from `start`, if anything. Changes that were taken back do not count."""
    before = [version for version in versions if version.timestamp <= start]
    after = [version for version in versions if version.timestamp > start]
    if not before or not any(version.kind == "change" for version in after):
        return None
    if before[-1].blob == after[-1].blob:
        return None
    report = compare(blobs.read(before[-1].blob), blobs.read(after[-1].blob), doc_type)
    # A page that lost or won most of its text was usually recorded badly on one of the two days.
    sizes = sorted((report.clauses_old, report.clauses_new))
    if sizes[0] < FEWEST_CLAUSES or sizes[0] < 0.6 * sizes[1] or not report.material:
        return None
    last = next(version for version in reversed(after) if version.kind == "change")
    return last, report


def changes(archive: Path, used: dict[tuple[str, str], Document], start: float) -> list[dict]:
    result = []
    for collection in COLLECTIONS:
        repo = archive / f"{collection}.git"
        documents = group_by_document(iter_versions(repo, collection))
        with BlobReader(repo) as blobs:
            for versions in documents.values():
                key = versions[0].service, versions[0].doc_type
                if key not in used or used[key].collection != collection:
                    continue
                if not (found := recent_change(versions, blobs, start, key[1])):
                    continue
                last, report = found
                result.append(
                    {
                        "service": key[0],
                        "type": key[1],
                        "date": day(last.timestamp),
                        "total": len(report.edits),
                        "material": len(report.material),
                        "possible": len(report.possible),
                        "silent": report.silent,
                        "edits": [edit_card(edit) for edit in report.material[:SHOWN]],
                    }
                )
    return sorted(result, key=lambda row: (row["date"], row["material"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="keep the downloaded repositories here")
    parser.add_argument("--only", nargs="*", help="read only these companies, for a quick try")
    args = parser.parse_args()
    now = datetime.now(UTC)
    start = now - timedelta(days=DAYS)
    alive = (now - timedelta(days=ALIVE)).strftime("%Y-%m-%d")
    temporary = None if args.archive else tempfile.TemporaryDirectory()
    archive = args.archive or Path(temporary.name)
    archive.mkdir(parents=True, exist_ok=True)
    # Some days more than needed, so that the version from before the period is there as well.
    since = (now - timedelta(days=DAYS + 60)).strftime("%Y-%m-%d")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch(name, archive, since), COLLECTIONS))
    dates = {name: change_dates(archive, name) for name in COLLECTIONS}
    pages: dict[tuple[str, str], str] = {}
    for name in COLLECTIONS:
        pages = links(archive, name) | pages

    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "companies").mkdir(parents=True)

    def write(path: str, content: object) -> None:
        text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        (args.out / path).write_text(text, encoding="utf-8")

    used: dict[tuple[str, str], Document] = {}
    companies: dict[str, list[tuple[Document, int]]] = defaultdict(list)
    broken: dict[str, list[str]] = defaultdict(list)
    for (service, doc_type), versions in sorted(current(archive).items()):
        if args.only and service not in args.only:
            continue
        name = f"{service} {doc_type}"
        changed = {doc.collection: dates[doc.collection].get(name, "") for doc in versions}
        versions.sort(key=lambda doc: "" if changed[doc.collection] >= alive else "late")
        for document in versions:
            clauses = len(Library([(doc_type, document.text)]).passages)
            if clauses >= FEWEST_CLAUSES:
                used[service, doc_type] = document
                companies[service].append((document, clauses))
                break
        else:
            broken[service].append(doc_type)
    if not args.only and len(companies) < FEWEST_COMPANIES:
        raise SystemExit(f"Only {len(companies)} companies were found. Nothing was written.")

    rank, judge = default_ranker(), ai_judge(default_scorer())
    index, names = [], set()
    for service, found in sorted(companies.items(), key=lambda item: item[0].lower()):
        found.sort(key=lambda pair: TYPES.index(pair[0].doc_type))
        name = slug(service)
        while name in names:
            name += "-2"
        names.add(name)
        docs = [
            {
                "type": document.doc_type,
                "repo": f"OpenTermsArchive/{document.collection}-versions",
                "sha": document.blob,
                "clauses": clauses,
                "changed": dates[document.collection].get(f"{service} {document.doc_type}"),
                "url": pages.get((service, document.doc_type)),
            }
            for document, clauses in found
        ]
        library = Library([(document.doc_type, document.text) for document, _ in found])
        matters = [finding.as_dict() for finding in find_matters(library, rank, judge)]
        write(f"companies/{name}.json", {"matters": matters})
        index.append({"name": service, "slug": name, "docs": docs, "missing": broken[service]})
    write("index.json", {"checked": now.isoformat(timespec="seconds"), "companies": index})
    recent = changes(archive, used, start.timestamp())
    write("changes.json", {"limits": default_scorer().thresholds, "days": DAYS, "changes": recent})
    size = sum(path.stat().st_size for path in args.out.rglob("*.json"))
    print(f"{len(index)} companies, {len(recent)} recent changes, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
