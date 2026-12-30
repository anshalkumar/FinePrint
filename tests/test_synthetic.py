import random

import pytest

from fineprint.synthetic import COSMETIC, MATERIAL, Generator, is_substantive

CLAUSE = (
    "We will not share your personal information, contacts, photos and messages with third parties "
    "without your consent, unless required by law, and we delete it within 30 days (see Section 5)."
)


@pytest.mark.parametrize("name", [*MATERIAL, *COSMETIC])
def test_every_rule_changes_the_text_or_declines(name):
    rule = (MATERIAL | COSMETIC)[name]
    for seed in range(20):
        changed = rule(CLAUSE, random.Random(seed))
        assert changed is None or changed != CLAUSE


def test_numbers_move_only_where_they_matter():
    rng = random.Random(3)
    deadline = MATERIAL["change_quantity"](CLAUSE, rng)
    reference = COSMETIC["renumber_reference"](CLAUSE, rng)
    assert "30 days" not in deadline and "Section 5" in deadline
    assert "30 days" in reference and "Section 5" not in reference


def test_dropping_a_negation_flips_the_promise():
    assert "We will share" in MATERIAL["drop_negation"](CLAUSE, random.Random(0))


def test_generator_is_deterministic_and_roughly_balanced():
    def draw():
        generator = Generator(["We may charge a fee when you cancel your booking late."], seed=7)
        return [generator.draw(CLAUSE) for _ in range(400)]

    first, second = draw(), draw()
    assert first == second
    share = sum(rewrite.material for rewrite in first) / len(first)
    assert 0.4 < share < 0.6


def test_substantive_sentences():
    assert is_substantive("You must notify us within thirty days of any change to your address.")
    assert not is_substantive("For more information, you may visit our help center at any time.")
