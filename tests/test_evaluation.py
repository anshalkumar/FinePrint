import numpy as np
import pytest

from fineprint.evaluation import (
    average_precision,
    best_threshold,
    bootstrap,
    cut_for_recall,
    f1,
    load_at_recall,
    paired_difference,
    roc_auc,
)
from fineprint.groups import company_of, split_of


def test_ranking_metrics_on_a_known_case():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    assert roc_auc(labels, scores) == pytest.approx(0.75)
    assert average_precision(labels, scores) == pytest.approx((1 + 2 / 3) / 2)


def test_ties_are_not_rewarded():
    labels = np.array([1, 0, 1, 0])
    assert roc_auc(labels, np.zeros(4)) == pytest.approx(0.5)


def test_reading_load_counts_what_must_be_read():
    labels = np.array([1] * 10 + [0] * 90)
    perfect = np.linspace(1, 0, 100)
    assert load_at_recall(labels, perfect, 0.9) == pytest.approx(0.09)
    assert load_at_recall(labels, -perfect, 0.9) == pytest.approx(0.99)


def test_the_lower_cut_off_keeps_most_positives():
    scores = np.linspace(1, 0.1, 10)
    assert cut_for_recall(np.ones(10), scores, 0.9) == pytest.approx(0.2)
    assert cut_for_recall(np.array([1] * 5 + [0] * 5), scores, 1.0) == pytest.approx(0.6)


def test_threshold_is_chosen_for_f1():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    threshold = best_threshold(labels, scores)
    assert f1(labels, (scores > threshold).astype(int)) == 1.0


def test_company_bootstrap_is_wider_when_companies_repeat_themselves():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 40)
    scores = labels + rng.normal(0, 1.5, 40)
    copies = np.repeat(np.arange(40), 10)
    alone = bootstrap(roc_auc, labels[copies], scores[copies], rounds=300)
    grouped = bootstrap(roc_auc, labels[copies], scores[copies], groups=copies, rounds=300)
    assert grouped[0] == alone[0]
    assert grouped[2] - grouped[1] > 2 * (alone[2] - alone[1])


def test_paired_difference_of_a_model_with_itself_is_zero():
    labels = np.array([0, 1] * 20)
    scores = np.linspace(0, 1, 40)
    assert paired_difference(roc_auc, labels, scores, scores, rounds=50) == (0.0, 0.0, 0.0)


def test_sister_services_stay_on_one_side_of_the_split():
    assert company_of("Instagram") == company_of("WhatsApp Business") == "meta"
    assert split_of("YouTube") == split_of("Google Play")
    assert split_of("Some New Startup") in {"train", "dev", "test"}
