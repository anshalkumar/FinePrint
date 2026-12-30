"""Read document histories out of Open Terms Archive git repositories.

Open Terms Archive stores one Markdown file per (service, document type) and one commit per
recorded version. The commit subject says why a version exists, which gives us a free label:
"Record new changes" / "Update" means the published text differed, while "Refilter" and "Apply
technical or declaration upgrade" mean only the scraper's own configuration changed.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

TECHNICAL_PREFIXES = ("Refilter", "Apply technical or declaration upgrade")
FIRST_PREFIXES = ("Start tracking", "First record")


@dataclass(frozen=True, slots=True)
class Version:
    """One recorded version of one document."""

    collection: str
    service: str
    doc_type: str
    commit: str
    timestamp: int
    kind: str  # "first", "change" or "technical"
    blob: str

    @property
    def doc_id(self) -> str:
        return f"{self.collection}/{self.service}/{self.doc_type}"


def commit_kind(subject: str) -> str:
    """Map an Open Terms Archive commit subject to the reason the version was recorded."""
    if subject.startswith(TECHNICAL_PREFIXES):
        return "technical"
    if subject.startswith(FIRST_PREFIXES):
        return "first"
    return "change"


def iter_versions(repo: Path, collection: str) -> Iterator[Version]:
    """Yield every version in the repository, oldest first."""
    process = subprocess.Popen(
        [
            "git",
            "-c",
            "core.quotepath=off",
            "-C",
            str(repo),
            "log",
            "--reverse",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--no-merges",
            "--root",
            "--format=%x01%H%x09%at%x09%s",
        ],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None
    commit, timestamp, kind = "", 0, "change"
    for line in process.stdout:
        line = line.rstrip("\n")
        if line.startswith("\x01"):
            commit, stamp, subject = line[1:].split("\t", 2)
            timestamp, kind = int(stamp), commit_kind(subject)
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            _, _, _, new_blob, status = meta.split(" ")
            if status == "D" or not path.endswith(".md") or path.count("/") != 1:
                continue
            service, name = path.split("/", 1)
            yield Version(
                collection, service, name.removesuffix(".md"), commit, timestamp, kind, new_blob
            )
    if process.wait() != 0:
        raise RuntimeError(f"git log failed in {repo}")


def group_by_document(versions: Iterator[Version]) -> dict[str, list[Version]]:
    """Group versions into per-document timelines, in chronological order."""
    documents: dict[str, list[Version]] = defaultdict(list)
    for version in versions:
        documents[version.doc_id].append(version)
    for timeline in documents.values():
        timeline.sort(key=lambda version: version.timestamp)
    return dict(documents)


class BlobReader:
    """Read file contents by blob id through one long-lived `git cat-file` process."""

    def __init__(self, repo: Path):
        self._process = subprocess.Popen(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def read(self, blob: str) -> str:
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None
        stdin.write(blob.encode() + b"\n")
        stdin.flush()
        header = stdout.readline().split()
        if len(header) != 3:
            raise KeyError(f"blob {blob} not found")
        content = stdout.read(int(header[2]))
        stdout.read(1)
        return content.decode("utf-8", errors="replace")

    def close(self) -> None:
        if self._process.stdin:
            self._process.stdin.close()
        self._process.wait()

    def __enter__(self) -> BlobReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
