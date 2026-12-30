from fineprint.encoding import (
    DEL_CLOSE,
    DEL_OPEN,
    INS_CLOSE,
    INS_OPEN,
    EditText,
    encode_inline,
    encode_pair,
)


def test_a_modified_clause_is_written_as_an_inline_diff():
    text = encode_inline(EditText("We keep it for 30 days.", "We keep it for 90 days."))
    assert text == f"We keep it for {DEL_OPEN} 30 {DEL_CLOSE} {INS_OPEN} 90 {INS_CLOSE} days."


def test_added_and_removed_clauses_are_fully_marked():
    assert encode_inline(EditText("", "You must pay.")) == f"{INS_OPEN} You must pay. {INS_CLOSE}"
    assert encode_inline(EditText("You must pay.", "")) == f"{DEL_OPEN} You must pay. {DEL_CLOSE}"


def test_context_comes_first():
    edit = EditText("", "Biometric data", "Privacy Policy", "What we collect", "We collect:")
    assert encode_inline(edit).startswith("Privacy Policy | What we collect | We collect: | ")


def test_long_unchanged_runs_are_trimmed():
    filler = " ".join(f"word{i}" for i in range(200))
    text = encode_inline(EditText(f"{filler} may {filler}", f"{filler} must {filler}"), context=5)
    assert len(text.split()) < 30
    assert "may" in text and "must" in text


def test_a_pair_marks_each_side_of_the_change():
    edit = EditText("We may share data.", "We will share data.", "Privacy Policy")
    old, new = encode_pair(edit)
    assert old == "Privacy Policy | We < may > share data."
    assert new == "We < will > share data."


def test_a_pair_says_when_there_is_no_partner():
    assert encode_pair(EditText("", "You must pay.")) == ("(no such clause)", "You must pay.")
    assert encode_pair(EditText("You must pay.", "")) == ("You must pay.", "(clause removed)")
