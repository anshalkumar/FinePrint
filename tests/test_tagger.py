import numpy as np
import pytest

from fineprint import tagger
from fineprint.tagger import Tagger, terms

TEXTS = [
    "All disputes are settled by binding arbitration.",
    "Disputes are settled by arbitration, not in court.",
    "You waive the right to a jury trial; arbitration is final and binding.",
    "We keep your data for thirty days.",
    "Your data is kept for as long as your account is open.",
    "We delete your data after thirty days.",
]
TARGETS = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]])


@pytest.fixture
def small() -> Tagger:
    """Two labels and three terms, with weights that are easy to follow."""
    return Tagger(
        labels=("arbitration", "retention"),
        vocabulary=["arbitration", "days", "thirty days"],
        idf=np.array([1.0, 1.0, 2.0]),
        weights=np.array([[4.0, -4.0], [0.0, 1.0], [-1.0, 5.0]]),
        bias=np.array([-1.0, -2.0]),
    )


def test_terms_are_words_and_word_pairs():
    found = terms("We don't sell DATA.")
    assert found[:4] == ["we", "don't", "sell", "data"]
    assert found[4:] == ["we don't", "don't sell", "sell data"]


def test_scores_follow_the_weights(small):
    scores = small(["Binding arbitration.", "We keep it for thirty days."])
    # One known term: its value is 1 after normalising, so the logits are weight + bias.
    assert scores[0] == pytest.approx(1 / (1 + np.exp([-3.0, 6.0])), abs=1e-6)
    # "days" and "thirty days" have the values 1 and 2 before the row is scaled to length 1.
    logits = np.array([-1.0 * 2, 1.0 + 5.0 * 2]) / np.sqrt(5) + [-1.0, -2.0]
    assert scores[1] == pytest.approx(1 / (1 + np.exp(-logits)), abs=1e-6)


def test_a_text_without_known_words_gets_the_bias(small):
    expected = np.tile(1 / (1 + np.exp(-small.bias)), (2, 1))
    assert small(["Привет", ""]) == pytest.approx(expected, abs=1e-6)


def test_saving_and_loading_keeps_the_scores(small, tmp_path):
    path = tmp_path / "tags.npz"
    tagger.save(path, {"terms": small, "privacy": small})
    loaded = tagger.load(path)
    assert list(loaded) == ["terms", "privacy"]
    assert loaded["privacy"].labels == small.labels
    assert loaded["terms"](TEXTS) == pytest.approx(small(TEXTS), abs=2e-3)


def test_training_gives_the_same_answers_as_scikit_learn():
    pytest.importorskip("sklearn")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    trained = tagger.fit(TEXTS, TARGETS, ("arbitration", "retention"), seen_in=1)
    scores = trained(["Any dispute goes to arbitration.", "We store data for thirty days."])
    assert scores[0, 0] > 0.5 > scores[0, 1]
    assert scores[1, 1] > 0.5 > scores[1, 0]

    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True)
    features = vectorizer.fit_transform(TEXTS)
    fresh = ["Data, data and more data: we keep your data in court.", "Binding arbitration binding"]
    for place in range(2):
        model = LogisticRegression(alpha=1 / 30, max_iter=2000, class_weight="balanced")
        model.fit(features, TARGETS[:, place])
        expected = model.predict_proba(vectorizer.transform(fresh))[:, 1]
        assert trained(fresh)[:, place] == pytest.approx(expected, abs=1e-4)
