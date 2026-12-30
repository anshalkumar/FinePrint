import pytest

from fineprint.ai_clauses import STATEMENTS, may_be_about_training, with_lead_in
from fineprint.groups import company_of, owner_of, split_of
from fineprint.outputs import AI, topic_groups


@pytest.mark.parametrize(
    "text",
    [
        "We may use your posts to train our artificial intelligence models.",
        "You can turn off model training in your settings.",
        "We use this information to improve our machine learning algorithms.",
        "You may not use our content to develop or fine-tune a large language model.",
    ],
)
def test_clauses_about_training_are_found(text):
    assert may_be_about_training(text)


@pytest.mark.parametrize(
    "text",
    [
        "We train our staff to protect your data.",
        "You must be at least 16 years old to open an account.",
        "Chat with our AI assistant at any time.",
    ],
)
def test_other_clauses_are_not(text):
    assert not may_be_about_training(text)


def test_the_sentence_above_a_list_counts():
    lead_in = "You may not use our services to train AI models for:"
    assert may_be_about_training("commercial purposes.", lead_in)
    assert with_lead_in("commercial purposes.", lead_in).endswith(
        "models for: | commercial purposes."
    )
    assert with_lead_in("Only the clause.") == "Only the clause."


def test_outputs_follow_the_statements():
    assert AI == ("ai:permits", "ai:denies", "ai:choice", "ai:restricts")
    assert len(STATEMENTS) == len(set(STATEMENTS.values())) == 4


def test_topics_depend_on_the_document():
    assert topic_groups("Privacy Policy") == topic_groups("Trackers Policy") == ("privacy",)
    assert topic_groups("Terms of Service") == ("terms",)
    assert topic_groups("") == ("terms", "privacy")


def test_owners_are_only_for_counting():
    assert owner_of("Blogger") == owner_of("YouTube") == "alphabet"
    assert company_of("Blogger") == "blogger"
    assert split_of("Instagram") == split_of("Facebook")
