from datetime import date

from fineprint.dates import stated_date
from fineprint.segment import Clause
from fineprint.timeline import DAY, State, durable_steps, usable


def clause(key: str) -> Clause:
    return Clause(text=key, heading="", lead_in="", key=key)


def history(*versions: tuple[int, str]) -> list[State]:
    """Build states from (day, "a b c") pairs, where each letter is a clause."""
    return [
        State(f"c{index}", day * DAY, False, [clause(key) for key in keys.split()])
        for index, (day, keys) in enumerate(versions)
    ]


def changes(states: list[State]) -> list[tuple[str, list[str], list[str]]]:
    return [
        (step.after.commit, [c.key for c in step.removed], [c.key for c in step.added])
        for step in durable_steps(states)
    ]


def test_a_lasting_change_is_reported_once():
    states = history((0, "a b"), (100, "a c"), (200, "a c"))
    assert changes(states) == [("c1", ["b"], ["c"])]


def test_a_clause_that_flickers_out_never_left():
    states = history((0, "a b"), (10, "a"), (12, "a b"), (100, "a b"))
    assert changes(states) == []


def test_a_clause_that_shows_up_for_a_day_was_never_there():
    states = history((0, "a"), (50, "a z"), (51, "a"), (100, "a"))
    assert changes(states) == []


def test_reordering_is_not_a_change():
    assert changes(history((0, "a b c"), (100, "c a b"))) == []


def test_a_removal_that_lasts_is_kept_even_if_the_clause_returns_much_later():
    states = history((0, "a b"), (100, "a"), (300, "a b"), (400, "a b"))
    assert changes(states) == [("c1", ["b"], []), ("c2", [], ["b"])]


def test_recent_changes_are_marked_provisional():
    steps = durable_steps(history((0, "a"), (100, "a b"), (200, "a b"), (205, "a b c")))
    assert [step.provisional for step in steps] == [False, True]


def test_error_pages_are_not_usable():
    full = " ".join(f"k{i}" for i in range(20))
    states = history((0, full), (1, "error"), (2, full), (3, "k1 k2 k3 k4 k5"), (4, full))
    assert [state.commit for state in usable(states)] == ["c0", "c2", "c4"]


def test_the_page_date_is_read_from_the_text():
    assert stated_date("Terms\n\nLast updated: March 5, 2024\n\nWelcome.") == date(2024, 3, 5)
    assert stated_date("Effective date: 05 March 2024. Welcome.") == date(2024, 3, 5)
    assert stated_date("We were founded in 2011.") is None


def test_stated_date_skips_dates_of_other_things():
    old_versions = "Terms (2014-2023): effective from June 16, 2014 until June 7, 2023"
    definition = (
        '"Effective Date" means, as applicable:\n(a) 25 May 2018, if you clicked to accept.'
    )
    law = "The Act No. 2300-1 dated February 7, 1992 applies."
    earlier = "Previous Terms of Use PDF Version Terms of Use June 2014"
    oldest = "Policy (April 2005 to June 2006): effective from April 2005 until June 21, 2006"
    log = "June 1, 2024: Updated the licence.\nSeptember 18, 2023: Added a section on comments."
    archive = "Older versions\n25 March 2013"
    condition = "The effective date applies if such date is after 25 May 2018."
    for text in (old_versions, definition, law, earlier, oldest, log, archive, condition):
        assert stated_date(text) is None


def test_stated_date_reads_every_date_in_a_line():
    line = "Valid from 7th of May 2020, updated 8th of May 2026."
    assert stated_date(line) == date(2026, 5, 8)
    assert stated_date("Versions:\nNovember 2, 2020 (current)August 6, 2020") == date(2020, 11, 2)
    assert stated_date("(Version date of this policy: April 5, 2021)") == date(2021, 4, 5)
    assert stated_date("Data Processing Terms, Version 6.0\n1 September 2023") == date(2023, 9, 1)
    notice = (
        "This version will go into effect on May 18, 2023. Until then, the current one applies."
    )
    assert stated_date(notice) == date(2023, 5, 18)
