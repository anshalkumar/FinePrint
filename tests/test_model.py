"""Checks on the trained model that ships with the package."""

import pytest

from fineprint.encoding import EditText
from fineprint.engine import compare
from fineprint.outputs import ALL
from fineprint.scorer import MODEL_FOLDER, Scorer

pytestmark = pytest.mark.skipif(
    not (MODEL_FOLDER / "model.onnx").exists(), reason="the model has not been exported yet"
)


@pytest.fixture(scope="module")
def model() -> Scorer:
    return Scorer(threads=1)


def test_the_config_matches_the_code(model):
    assert tuple(model.outputs) == ALL
    assert set(model.thresholds) >= {name for name in ALL if not name.startswith("other:")}


@pytest.mark.parametrize(
    ("old", "cosmetic", "material"),
    [
        (
            "We keep your messages for 30 days after you delete your account.",
            "We keep your messages for thirty days after you delete your account.",
            "We keep your messages for 300 days after you delete your account.",
        ),
        (
            "We do not sell your personal information to advertisers.",
            "We don't sell your personal information to advertisers.",
            "We may sell your personal information to advertisers.",
        ),
        (
            "You can bring a claim in the courts of your home country.",
            "You can bring a claim in the courts of your country of residence.",
            "You can only bring a claim through binding individual arbitration.",
        ),
    ],
)
def test_a_new_meaning_scores_above_a_rewording(model, old, cosmetic, material):
    low, high = model([EditText(old, cosmetic), EditText(old, material)])["material"]
    assert high > low
    assert high >= model.thresholds["material"]


def test_scores_do_not_depend_on_the_batch(model):
    short = EditText("", "You must be 18 or older to use the service.")
    long = EditText("", "We collect your name, address and payment details. " * 12)
    alone = model([short])["material"][0]
    together = model([short, long])["material"][0]
    assert alone == pytest.approx(together, abs=0.05)


def test_the_example_files(model):
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "examples"
    old, new = ((folder / name).read_text(encoding="utf-8") for name in ("old.md", "new.md"))
    report = compare(old, new, "Terms of Service", model)
    top = " ".join(edit.new + edit.old for edit in report.edits[:7])
    assert "arbitration" in top
    assert "180 days" in top
    assert report.silent
