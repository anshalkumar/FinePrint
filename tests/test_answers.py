"""What matters in a document, and answers to questions about it."""

import json
import urllib.error

import numpy as np
import pytest

from fineprint import ranker
from fineprint.answers import FOUND, NOTHING, answer, matter_of
from fineprint.browser import Desk
from fineprint.matters import GOOD, MATTERS, NOTE, WATCH, ai_judge, find_matters
from fineprint.retrieval import Library, stems
from fineprint.scorer import default_scorer

TERMS = """# Terms

## Your account

You must be at least 13 years old to use the service.
We may suspend or terminate your account at any time, for any reason, without notice to you.
You may cancel your subscription at any time in the settings of your account.

## Payments

Your plan renews automatically every month until you cancel it.
All payments are non-refundable, and we give no credit for unused time.

## Disputes

You and the company agree to waive the right to take part in a class action.
Any dispute will be resolved by binding arbitration and not in a court.
"""
PRIVACY = """# Privacy Policy

We do not sell your personal information to anyone.
We may use the photos and messages that you upload to train our artificial intelligence models.
We delete the log files of the service after 90 days.
"""
DOCUMENTS = [("Terms of Service", TERMS), ("Privacy Policy", PRIVACY)]


def shared_words(pairs):
    """Stands in for the cross-encoder: clauses that share more words with the question win."""
    scores = []
    for question, clause in pairs:
        shared = set(stems(question)) & set(stems(clause))
        scores.append(3.0 * len(shared - set(stems("do you your the a to can they it of"))) - 6.0)
    return np.array(scores, dtype=np.float32)


@pytest.fixture(scope="module")
def judge():
    return ai_judge(default_scorer())


def reading(name: str, text: str) -> str | None:
    matter = next(matter for matter in MATTERS if matter.name == name)
    found = matter.reading(text)
    return found.level if found else None


@pytest.mark.parametrize(
    ("name", "text", "level"),
    [
        ("selling", "We do not sell your personal information.", GOOD),
        ("selling", "And no, we don’t sell your personal data.", GOOD),
        ("selling", "We do not sell your personal information unless you agree to it.", None),
        ("selling", "We do not sell the personal information of children under 16.", None),
        ("selling", "This disclosure may be considered a “sale” under state law.", WATCH),
        ("license", "You grant us a worldwide, royalty-free licence to use your content.", WATCH),
        ("license", "We grant you a worldwide licence to use the app.", None),
        ("disputes", "You waive any right to bring a class action.", WATCH),
        ("disputes", "If you opt out, you do not waive the right to a class action.", None),
        ("termination", "We may terminate your account at any time without notice.", WATCH),
        ("termination", "You may terminate your account at any time for any reason.", None),
        ("changes", "Your continued use of the service means that you accept them.", WATCH),
        ("changes", "We will notify you at least 30 days in advance.", GOOD),
        ("refunds", "Payments are non-refundable.", WATCH),
        ("renewal", "The plan will automatically renew each month.", WATCH),
        ("renewal", "You can turn off auto-renew in the settings.", None),
        ("retention", "Backups are deleted after 30 days.", NOTE),
        ("liability", "Our liability will not exceed the amount paid by you.", WATCH),
    ],
)
def test_readings(name, text, level):
    assert reading(name, text) == level


def test_what_matters_puts_warnings_first(judge):
    found = find_matters(Library(DOCUMENTS), shared_words, judge)
    by_name = {finding.matter.name: finding for finding in found}
    levels = [finding.level for finding in found]
    assert levels == sorted(levels, key=[WATCH, NOTE, GOOD].index)
    assert by_name["ai"].level == WATCH
    assert by_name["ai"].passage.doc == "Privacy Policy"
    assert by_name["selling"].level == GOOD
    assert "13 years" in by_name["age"].passage.clause.text
    assert not {"cancel", "security", "ownership"} & set(by_name)  # only the chat knows these


def test_an_answer_is_a_quote_from_the_documents(judge):
    found = answer(Library(DOCUMENTS), "Can I get a refund?", shared_words, judge)
    assert found.status == FOUND
    assert "non-refundable" in found.quotes[0].passage.clause.text
    for quote in found.quotes:
        assert quote.passage.clause.text in TERMS + PRIVACY


@pytest.mark.parametrize("question", ["hello", "", "???", "what is the capital of France"])
def test_no_answer_is_made_up(question, judge):
    found = answer(Library(DOCUMENTS), question, shared_words, judge)
    assert (found.status, found.quotes) == (NOTHING, ())


def test_empty_documents(judge):
    library = Library([("Terms of Service", "")])
    assert find_matters(library, shared_words, judge) == []
    assert answer(library, "Do they sell my data?", shared_words, judge).status == NOTHING


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("do they give my data to the police", "authorities"),
        ("how long do they keep my data after I delete my account", "retention"),
        ("can they delete my account", "termination"),
        ("who owns my posts", "ownership"),
        ("is my code used to train ai", "ai"),
        ("how do i cancel", "cancel"),
        ("what is the meaning of life", None),
    ],
)
def test_questions_find_their_matter(question, name):
    found = matter_of(question)
    assert (found.name if found else None) == name


@pytest.mark.parametrize("question", [None, "Do they train AI on my photos?", "can i sue", "hello"])
def test_the_page_gets_the_same_result(question):
    """The web page runs the networks itself, in several rounds and in batches of one."""
    scorer = default_scorer()

    def one_by_one(pairs):
        return np.concatenate([scorer.network([pair], 1) for pair in pairs] or [np.zeros(0)])

    class OneByOne(type(scorer)):
        def score_pairs(self, pairs, batch=1):
            return 1 / (1 + np.exp(-one_by_one(pairs)))

    judge = ai_judge(OneByOne(threads=1))
    desk = Desk(json.dumps(DOCUMENTS))
    desk.ask(question)
    rounds = 0
    while "network" in (step := json.loads(desk.step())):
        rounds += 1
        assert rounds < 6
        # The tokens are tested in test_browser.py, so the texts can be scored directly here.
        assert len(step["inputs"]) == len(desk.pairs)
        scores = one_by_one(desk.pairs) if step["network"] == "edits" else shared_words(desk.pairs)
        desk.tell(step["network"], scores.tolist())
    library = Library(DOCUMENTS)
    if question is None:
        wanted = [finding.as_dict() for finding in find_matters(library, shared_words, judge)]
    else:
        wanted = answer(library, question, shared_words, judge).as_dict()
    assert step["result"] == json.loads(json.dumps(wanted))


def test_the_real_ranker():
    try:
        ranker.download()
    except urllib.error.URLError as error:
        pytest.skip(f"the model could not be downloaded: {error}")
    found = ranker.ask(DOCUMENTS, "how old do I have to be to sign up")
    assert found.status == FOUND
    assert "13 years" in found.quotes[0].passage.clause.text
    assert ranker.ask(DOCUMENTS, "who won the world cup").status == NOTHING
