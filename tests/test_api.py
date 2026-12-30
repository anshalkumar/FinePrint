import pytest
from fastapi.testclient import TestClient

from fineprint import api


@pytest.fixture
def client(monkeypatch, scorer):
    scorer.config = {"name": "stand-in"}
    monkeypatch.setattr("fineprint.engine.default_scorer", lambda: scorer)
    monkeypatch.setattr("fineprint.api.default_scorer", lambda: scorer)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_diff(client):
    body = {
        "old": "You can bring any claim in the courts of your country.",
        "new": "You agree that every claim will be settled by binding arbitration.",
    }
    answer = client.post("/api/diff", json=body)
    assert answer.status_code == 200
    data = answer.json()
    assert data["edits_material"] == 1
    assert "arbitration" in data["edits"][0]["new"]


def test_oversized_text_is_refused(client):
    answer = client.post("/api/diff", json={"old": "", "new": "x" * (api.LONGEST + 1)})
    assert answer.status_code == 422


def test_the_page_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "FinePrint" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200
    assert client.get("/../api.py").status_code == 404
