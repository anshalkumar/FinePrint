import pytest

from fineprint.segment import canonical, segment, split_sentences, strip_enumerator, strip_markup

POLICY = """
Home | About | Careers

Privacy Policy
==============

We collect the following information from you:

*   Your name and email address
*   Biometric data

## 3. Sharing

3.1 We share your data with [advertisers](https://example.com/x?track=1), e.g. social networks. You
can object to this at any time.
"""


def test_clauses_keep_heading_and_list_introduction():
    clauses = segment(POLICY)
    biometric = next(clause for clause in clauses if clause.text == "Biometric data")
    assert biometric.lead_in == "We collect the following information from you:"
    assert biometric.heading == "Privacy Policy"
    assert clauses[-1].heading == "Sharing"


def test_navigation_and_enumerators_are_dropped():
    texts = [clause.text for clause in segment(POLICY)]
    assert not any("Careers" in text for text in texts)
    assert "We share your data with advertisers, e.g. social networks." in texts
    assert "You can object to this at any time." in texts


def test_link_targets_never_reach_the_key():
    first = segment("We share your data with our [partners](https://a.example/?utm=1) as needed.")
    second = segment("We share your data with our [partners](https://b.example/?utm=2) as needed.")
    assert first[0].key == second[0].key


def test_documents_in_other_languages_are_skipped():
    french = (
        "Nous collectons les informations que vous nous fournissez lorsque vous utilisez nos "
        "services, notamment votre nom et votre adresse électronique.\n\n"
        "Vous pouvez à tout moment demander la suppression de votre compte en écrivant à notre "
        "équipe chargée de la protection des données."
    )
    assert segment(french) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Acme Inc. may change this. You agree.", ["Acme Inc. may change this.", "You agree."]),
        ("See Sec. 5 for details. It applies.", ["See Sec. 5 for details.", "It applies."]),
        ("One sentence only", ["One sentence only"]),
    ],
)
def test_sentence_splitting_respects_abbreviations(text, expected):
    assert split_sentences(text) == expected


@pytest.mark.parametrize("prefix", ["3.2 ", "(b) ", "Section 4. ", "iv) ", "(xxi)"])
def test_enumerators_are_removed(prefix):
    assert strip_enumerator(f"{prefix}You agree to these terms.") == "You agree to these terms."


def test_markup_and_case_do_not_change_the_key():
    left = strip_markup("**We** _never_ sell your&nbsp;data\\.")
    assert left == "We never sell your data."
    assert canonical(left) == canonical("WE NEVER SELL YOUR DATA")
