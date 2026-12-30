"""The counting behind the findings, on small made-up tables."""

import importlib.util
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "12_analyse.py"


@pytest.fixture(scope="module")
def analyse():
    spec = importlib.util.spec_from_file_location("analyse", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


READ = pd.DataFrame(
    {
        "company": ["acme"],
        "lead_in": [""],
        "text": ["We may use the posts you share with us to train our AI models."],
        "permits": [1],
        "denies": [0],
        "choice": [0],
        "restricts": [0],
    }
)


def stamp(day: str) -> float:
    return pd.Timestamp(day, tz="UTC").timestamp()


def clause(text: str, service: str = "Acme", since: str = "2023-03-10", until=None) -> dict:
    return {
        "service": service,
        "doc_id": service,
        "lead_in": "",
        "text": text,
        "from_time": stamp(since),
        "to_time": stamp(until) if until else None,
    }


def test_near_copies_take_the_label_of_the_clause_that_was_read(analyse):
    table = pd.DataFrame(
        [
            clause("We may use the posts you share with us to train our AI models."),
            clause("We may use any posts you share with us to train our AI models."),
            clause("We may not use the posts you share with us to train our AI models."),
            clause("We may use the posts you share to train our AI models.", service="Other"),
        ]
    )
    found = analyse.with_labels(table, READ)
    assert found.read.tolist() == [True, True, False, False]
    assert found.permits.tolist() == [True, True, False, False]


def test_a_company_counts_while_it_has_the_clause(analyse):
    text = READ.text[0]
    clauses = analyse.with_labels(
        pd.DataFrame([clause(text, since="2023-03-10", until="2023-05-20")]), READ
    )
    spans = pd.DataFrame(
        {
            "doc_id": ["Acme", "Quiet", "Late"],
            "service": ["Acme", "Quiet", "Late"],
            "start": [stamp("2020-01-01"), stamp("2021-01-01"), stamp("2023-02-01")],
            "end": [stamp("2024-01-01")] * 3,
        }
    )
    result = analyse.adoption(clauses, spans, "2023-01-01", "2023-07-01", "2023-06-01")
    assert result["companies"] == 2  # "Late" was not recorded at the start
    assert result["months"][0] == "2023-01"
    assert result["permits"] == [0, 0, 0, 0.5, 0.5, 0, 0]
    assert result["any"] == result["permits"]
    assert result["restricts"] == [0] * 7
    assert result["clauses_not_read"] == 0


def test_an_update_recorded_twice_counts_once(analyse):
    documents = pd.DataFrame(
        {
            "doc_id": ["long", "short"],
            "service": "Acme",
            "doc_type": "Terms of Service",
            "first_time": [100, 50],
            "last_time": [900, 300],
        }
    )
    updates = pd.DataFrame(
        {
            "doc_id": ["long", "short", "short"],
            "service": "Acme",
            "doc_type": "Terms of Service",
            "time_new": [200, 200, 60],
        }
    )
    kept = analyse.without_twins(updates, documents)
    assert list(zip(kept.doc_id, kept.time_new, strict=True)) == [("long", 200), ("short", 60)]


def test_shares_come_with_an_interval_over_companies(analyse):
    table = pd.DataFrame({"service": ["A", "A", "B", "C"], "silent": [True, True, False, False]})
    found = analyse.share(table, "silent")
    assert found["value"] == 0.5
    assert found["low"] < 0.5 < found["high"]
    assert (found["updates"], found["companies"]) == (4, 3)


def test_a_switch_between_two_recorded_variants_is_noticed(analyse):
    edits = pd.DataFrame(
        [
            ("doc", "2023-01-01", "You can sue us at home.", "You must go to arbitration."),
            ("doc", "2023-06-01", "", "You must be 18 years old."),
            ("doc", "2023-09-01", "You must go to arbitration.", "You can sue us at **home**."),
            ("doc", "2024-01-01", "", "We share your location."),
            ("doc", "2024-02-01", "We share your location.", ""),
            ("other", "2025-01-01", "", "You can sue us at home."),
        ],
        columns=["doc_id", "day", "old", "new"],
    )
    edits["time_new"] = edits.day.map(stamp).astype(int)
    # The location clause was there for one month only.
    assert analyse.is_switch(edits).tolist() == [True, False, True, True, True, False]


def test_only_a_date_that_is_clearly_older_makes_an_update_silent(analyse):
    from datetime import date

    january, june = date(2024, 1, 15), date(2024, 6, 1)
    updates = pd.DataFrame(
        [
            ("kept", january, january, january),
            ("moved at once", january, june, june),
            ("moved a little later", january, january, june),
            ("the date announced this change", june, june, june),
            ("only the month is known", date(2024, 5, 1), date(2024, 5, 1), date(2024, 5, 1)),
            ("lost its date", january, january, None),
        ],
        columns=["name", "stated_old", "stated_new", "stated_later"],
    ).assign(time_new=int(stamp("2024-06-10")))
    marked = analyse.mark_silent(updates).set_index("name").silent
    assert marked.to_dict() == {
        "kept": True,
        "moved at once": False,
        "moved a little later": False,
        "the date announced this change": False,
        "only the month is known": False,
    }
