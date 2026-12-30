import json

import pytest

from fineprint import cli
from fineprint.engine import compare

OLD = """
Terms of Service

Last updated: March 5, 2024

Welcome to our service and thank you for being here with us.

You can bring any claim against us in the courts of your country.

You can write to our support team at any time if you have a question.
"""
NEW = """
Terms of Service

Last updated: March 5, 2024

Welcome to our service, and thank you for being here with us today.

You agree that every claim against us will be settled by binding arbitration.

You can write to our support team at any time if you have a question.
"""


def test_the_edit_that_matters_comes_first(scorer):
    report = compare(OLD, NEW, "Terms of Service", scorer)
    assert "arbitration" in report.edits[0].new
    assert [edit.material for edit in report.edits] == sorted(
        (edit.material for edit in report.edits), reverse=True
    )
    assert report.edits[0].topics == ("Arbitration",)
    assert report.edits[-1].topics == ()


def test_a_material_change_under_an_old_date_is_silent(scorer):
    assert compare(OLD, NEW, scorer=scorer).silent
    assert not compare(OLD, NEW.replace("March 5", "April 9"), scorer=scorer).silent
    assert not compare(OLD.replace("Last updated: March 5, 2024", ""), NEW, scorer=scorer).silent


def test_an_uncertain_edit_gets_its_own_group(scorer):
    fresh = NEW + "\nWe refund unused months when you cancel your subscription with us.\n"
    report = compare(OLD, fresh, "Terms of Service", scorer)
    assert ["refund" in edit.new for edit in report.possible] == [True]
    assert report.possible[0] not in report.material
    assert report.as_dict()["edits_possible"] == 1
    printed = cli.format_report(report, top=20, everything=True, color=False)
    assert "1 of them changes what the text means, 1 more might" in printed
    places = [printed.index(words) for words in ("arbitration", "Might change", "refund", "Keep")]
    assert places == sorted(places)


def test_reordering_and_markup_are_not_edits(scorer):
    first, *rest = OLD.strip().split("\n\n")
    shuffled = "\n\n".join([first, *reversed(rest)])
    assert compare(OLD, shuffled.replace("Welcome", "**Welcome**"), scorer=scorer).edits == []


def test_identical_and_empty_documents(scorer):
    assert compare(OLD, OLD, scorer=scorer).edits == []
    report = compare("", NEW, scorer=scorer)
    assert {edit.kind for edit in report.edits} == {"added"}
    assert compare("", "", scorer=scorer).edits == []


def test_a_text_without_english_clauses_is_reported(scorer):
    report = compare(OLD, "合同条款\n\n您同意遵守本协议的所有条款和条件。", scorer=scorer)
    assert report.notes == ["No English clauses were found in the new version."]


def test_report_can_be_serialised(scorer):
    data = json.loads(json.dumps(compare(OLD, NEW, scorer=scorer).as_dict()))
    assert data["edits_total"] == len(data["edits"])
    assert data["edits"][0]["spans"]
    assert data["silent"] is True


@pytest.fixture
def files(tmp_path, monkeypatch, scorer):
    monkeypatch.setattr("fineprint.engine.default_scorer", lambda: scorer)
    old, new = tmp_path / "old.md", tmp_path / "new.md"
    old.write_text(OLD, encoding="utf-8")
    new.write_text(NEW, encoding="utf-8")
    return str(old), str(new)


def test_command_line_prints_a_ranked_report(files, capsys):
    assert cli.main(["diff", *files]) == 0
    printed = capsys.readouterr().out
    assert "1 of them changes what the text means" in printed
    assert "Silent edit" in printed
    assert "arbitration" in printed


def test_command_line_json(files, capsys):
    assert cli.main(["diff", *files, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["edits_material"] == 1


def test_command_line_explains_a_missing_file(files, capsys):
    assert cli.main(["diff", files[0], "missing.md"]) == 2
    assert "missing.md" in capsys.readouterr().err


def test_command_line_reads_files_from_windows_editors(files, tmp_path, capsys):
    marked, other = tmp_path / "marked.md", tmp_path / "other.md"
    marked.write_text(NEW, encoding="utf-8-sig")
    assert cli.main(["diff", files[1], str(marked)]) == 0
    assert capsys.readouterr().out.startswith("0 edits")
    other.write_text(NEW, encoding="utf-16")
    assert cli.main(["diff", files[1], str(other)]) == 2
    assert "UTF-8" in capsys.readouterr().err


def test_a_clause_about_ai_training_is_marked(scorer):
    fresh = NEW + "\nWe may use the photos you upload to train our models and improve them.\n"
    report = compare(OLD, fresh, "Terms of Service", scorer)
    marked = [edit for edit in report.edits if edit.ai]
    assert [edit.ai for edit in marked] == [("permits",)]
    assert "photos" in marked[0].new
