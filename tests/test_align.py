import pytest

from fineprint.align import align
from fineprint.diffing import render, word_diff
from fineprint.segment import Clause, canonical


def clauses(*texts: str) -> list[Clause]:
    return [Clause(text, "", "", canonical(text)) for text in texts]


def test_reworded_clauses_are_paired_with_the_best_partner():
    old = clauses(
        "We keep your data for 30 days after you close your account.",
        "We keep your payment records for seven years.",
    )
    new = clauses(
        "We keep your payment records for ten years.",
        "We keep your data for 90 days after you close your account.",
    )
    pairs = {(edit.old_text, edit.new_text) for edit in align(old, new)}
    assert pairs == {(old[0].text, new[1].text), (old[1].text, new[0].text)}


def test_unrelated_clauses_become_a_removal_and_an_addition():
    edits = align(
        clauses("Our offices are closed on public holidays."),
        clauses("You waive any right to a jury trial."),
    )
    assert sorted(edit.kind for edit in edits) == ["added", "removed"]


def test_a_split_sentence_is_one_edit():
    old = clauses("You may cancel at any time and we will refund the unused part of your fee.")
    new = clauses("You may cancel at any time.", "We will refund the unused part of your fee.")
    edits = align(old, new)
    assert len(edits) == 1
    assert edits[0].kind == "modified"
    assert len(edits[0].new) == 2


def test_empty_sides():
    assert align([], []) == []
    assert [edit.kind for edit in align([], clauses("You agree to pay all fees."))] == ["added"]
    assert [edit.kind for edit in align(clauses("You agree to pay all fees."), [])] == ["removed"]


def test_word_diff_marks_only_what_changed():
    spans = word_diff("We keep data for 30 days.", "We keep data for 90 days.")
    assert [(span.op, span.text.strip()) for span in spans] == [
        ("same", "We keep data for"),
        ("del", "30"),
        ("ins", "90"),
        ("same", "days."),
    ]


def test_word_diff_ignores_case_and_reads_as_phrases():
    assert [span.op for span in word_diff("Your DATA is safe", "your data is safe")] == ["same"]
    diff = render(word_diff("sell or rent it", "share or lend it"))
    assert diff == "[-sell or rent-] {+share or lend+} it"


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("Keep it for 30 days.", "Keep it for 90 days.", "Keep it for [-30-] {+90+} days."),
        ("We share data.", "We share data, if asked.", "We share data{+, if asked+}."),
        ("We share data with others.", "We share data.", "We share data [-with others-]."),
        ("See us (here).", "See us (there).", "See us ([-here-] {+there+})."),
    ],
)
def test_spaces_fall_where_a_reader_expects_them(old, new, expected):
    assert render(word_diff(old, new)) == expected
