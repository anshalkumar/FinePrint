import subprocess

import pytest

from fineprint.history import BlobReader, commit_kind, group_by_document, iter_versions


@pytest.fixture
def repo(tmp_path):
    """A small repository with the layout and commit subjects of Open Terms Archive."""

    def git(*arguments: str) -> None:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", "-C", tmp_path, *identity, *arguments], check=True)

    git("init", "-q")
    page = tmp_path / "Example" / "Privacy Policy.md"
    page.parent.mkdir()
    (tmp_path / "README.md").write_text("not a document", encoding="utf-8")
    for subject, text in (
        ("First record of Example Privacy Policy", "We keep it for 30 days."),
        ("Record new changes of Example Privacy Policy", "We keep it for 90 days. Ça va?"),
        ("Apply technical or declaration upgrade on Example Privacy Policy", "We keep it."),
    ):
        page.write_text(text, encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", subject)
    return tmp_path


def test_versions_come_oldest_first_with_the_reason_they_exist(repo):
    versions = list(iter_versions(repo, "demo"))
    assert [version.kind for version in versions] == ["first", "change", "technical"]
    assert {version.doc_id for version in versions} == {"demo/Example/Privacy Policy"}


def test_the_text_of_a_version_can_be_read(repo):
    timeline = group_by_document(iter_versions(repo, "demo"))["demo/Example/Privacy Policy"]
    with BlobReader(repo) as reader:
        assert reader.read(timeline[1].blob) == "We keep it for 90 days. Ça va?"
        assert reader.read(timeline[0].blob) == "We keep it for 30 days."
        with pytest.raises(KeyError):
            reader.read("0" * 40)


def test_older_commit_subjects_are_understood():
    assert commit_kind("Start tracking Example Terms of Service") == "first"
    assert commit_kind("Update Example Terms of Service") == "change"
    assert commit_kind("Refilter Example Terms of Service") == "technical"
