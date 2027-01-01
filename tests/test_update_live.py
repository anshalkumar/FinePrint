"""The daily refresh, on a small archive made for the test."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fineprint.history import BlobReader, group_by_document, iter_versions

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "update_live.py"
spec = importlib.util.spec_from_file_location("update_live", SCRIPT)
update_live = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = update_live  # dataclasses look their module up
spec.loader.exec_module(update_live)

DAY = 24 * 3600
NOW = 1_800_000_000
TEXT = "".join(
    f"You can use feature number {n} of the service for the work that you do at home.\n\n"
    for n in range(20)
)
CHANGE = "You agree that any dispute will be resolved by binding arbitration and not in court.\n"


@pytest.fixture
def archive(tmp_path):
    """`archive([(days ago, subject, text), ...])` returns a repository with these versions."""

    def build(versions):
        repo = tmp_path / "contrib.git"
        subprocess.run(["git", "init", "-q", "-b", "main", repo], check=True)
        path = repo / "Shop" / "Terms of Service.md"
        path.parent.mkdir()
        for age, subject, text in versions:
            path.write_text(text, encoding="utf-8")
            stamp = f"{NOW - age * DAY} +0000"
            who = {
                f"GIT_{role}_{part}": value
                for role in ("AUTHOR", "COMMITTER")
                for part, value in (("NAME", "t"), ("EMAIL", "t@example.com"), ("DATE", stamp))
            }
            subprocess.run(["git", "-C", repo, "add", "."], check=True)
            subprocess.run(
                ["git", "-C", repo, "commit", "-q", "--allow-empty", "-m", subject],
                check=True,
                env=os.environ | who,
            )
        return repo

    return build


def change(repo):
    (versions,) = group_by_document(iter_versions(repo, "contrib")).values()
    with BlobReader(repo) as blobs:
        return update_live.recent_change(versions, blobs, NOW - 30 * DAY, "Terms of Service")


NEW = "Record new changes of Shop Terms of Service"


def test_a_change_is_found(archive, monkeypatch, scorer):
    monkeypatch.setattr("fineprint.engine.default_scorer", lambda: scorer)
    last, report = change(archive([(50, "First record of Shop", TEXT), (5, NEW, TEXT + CHANGE)]))
    assert update_live.day(last.timestamp) == update_live.day(NOW - 5 * DAY)
    assert [edit.new for edit in report.material] == [CHANGE.strip()]


@pytest.mark.parametrize(
    "versions",
    [
        # taken back again
        [(50, "First record of Shop", TEXT), (9, NEW, TEXT + CHANGE), (5, NEW, TEXT)],
        # before the period
        [(60, "First record of Shop", TEXT), (40, NEW, TEXT + CHANGE)],
        # most of the page is gone, so the recording failed
        [(50, "First record of Shop", TEXT + CHANGE), (5, NEW, TEXT[:400])],
        # only the recorder changed
        [(50, "First record of Shop", TEXT), (5, "Refilter Shop Terms", TEXT + CHANGE)],
        # nothing to compare with
        [(5, "First record of Shop", TEXT)],
    ],
)
def test_noise_is_not_a_change(archive, monkeypatch, scorer, versions):
    monkeypatch.setattr("fineprint.engine.default_scorer", lambda: scorer)
    assert change(archive(versions)) is None


def test_slugs():
    assert update_live.slug("DALL·E") == "dalle"
    assert update_live.slug("Booking.com") == "booking-com"
    assert update_live.slug("知乎") == "company"
