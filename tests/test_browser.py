"""The web page has its own tokenizer and matching code. Both have to agree with the originals."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from fineprint.browser import Comparison
from fineprint.engine import compare
from fineprint.matching import assign, coverage, similarities
from fineprint.scorer import MODEL_FOLDER, Scorer
from fineprint.wordpiece import WordPiece

ROOT = Path(__file__).resolve().parents[1]
EDITS = [
    json.loads(line)
    for line in (ROOT / "data/annotations/edits.jsonl").read_text(encoding="utf-8").splitlines()
]
ODD = [
    "",
    "a" * 101,
    "Ünïcödé ΣΑΣ İstanbul",
    "日本語 text",
    "x\u200by\u00a0z\ttab",
    "€5 “q” — [SEP]",
]


def test_the_tokenizer_gives_the_same_ids():
    stored = json.loads((MODEL_FOLDER / "tokenizer.json").read_text(encoding="utf-8"))
    ours = WordPiece(stored["model"]["vocab"], 256)
    theirs = Tokenizer.from_file(str(MODEL_FOLDER / "tokenizer.json"))
    theirs.enable_truncation(256)
    pairs = [(edit["old"], edit["new"]) for edit in EDITS]
    pairs += [(text * times, "We sell data. " * 90) for text in ODD[:5] for times in (1, 40)]
    pairs += [("We sell data. " * 90, "Short."), ("Short.", ODD[5].replace("[SEP]", ""))]
    for pair in pairs:
        wanted = theirs.encode(*pair)
        assert ours.encode(*pair) == (wanted.ids, wanted.type_ids), pair


def test_two_steps_give_the_same_report():
    old, new = ((ROOT / "examples" / f"{name}.md").read_text("utf-8") for name in ("old", "new"))
    scorer = Scorer(threads=1)
    comparison = Comparison(old, new, "Terms of Service")
    inputs = json.loads(comparison.prepare())
    logits = [
        scorer.session.run(
            ["logits"],
            {
                "input_ids": np.array([ids]),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "token_type_ids": np.array([types]),
            },
        )[0][0, 0]
        for ids, types in inputs
    ]
    found = json.loads(comparison.finish(logits))
    wanted = compare(old, new, "Terms of Service", scorer).as_dict()
    for name in ("edits_total", "edits_material", "edits_possible", "silent", "stated_new"):
        assert found[name] == wanted[name]
    assert [edit["new"] for edit in found["edits"][:5]] == [
        edit["new"] for edit in wanted["edits"][:5]
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_javascript_matching_agrees():
    pick = random.Random(1)
    rows = pick.sample([edit for edit in EDITS if edit["old"] and edit["new"]], 40)
    old = [edit["old"] for edit in rows] + ["", "same 😀 text"]
    new = [edit["new"] for edit in rows[5:]] + ["", "same 😀 text!"]
    parts = [(new[i][: len(new[i]) // 2], new[i]) for i in range(20)]
    parts += [(a, b) for a in old[:12] for b in new[:12] if len(a) <= len(b)]
    parts += [("abcd efgh", "efgh abcd"), ("terms", "terms")]
    # Few distinct values, so that many assignments tie.
    tables = [
        np.array([[pick.randint(0, 3) for _ in range(w)] for _ in range(9)]) for w in (5, 9, 14)
    ]
    tables = [-table / 4 for table in tables]
    task = {
        "old": old,
        "new": new,
        "parts": parts,
        "tables": [[table.ravel().tolist(), *table.shape] for table in tables],
    }
    module = json.dumps((ROOT / "site/matching.js").as_uri())
    script = f"""
        import {{ similarities, coverage, assign }} from {module};
        import {{ readFileSync }} from "node:fs";
        const task = JSON.parse(readFileSync(0, "utf8"));
        console.log(JSON.stringify({{
          similarities: Array.from(similarities(task.old, task.new)),
          parts: task.parts.map(([part, whole]) => coverage(part, whole)),
          tables: task.tables.map((table) => assign(...table)),
        }}));
    """
    ran = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(task),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert ran.returncode == 0, ran.stderr
    found = json.loads(ran.stdout)

    wanted = similarities(old, new)
    ours = np.array(found["similarities"]).reshape(wanted.shape)
    assert np.allclose(
        np.where(wanted >= 0.5, wanted, 0), np.where(ours >= 0.5, ours, 0), atol=1e-6
    )
    for (part, whole), score in zip(parts, found["parts"], strict=True):
        exact = coverage(part, whole)
        assert score == pytest.approx(exact, abs=1e-6) or (score == 0 and exact < 0.8)
    for table, (left, right) in zip(tables, found["tables"], strict=True):
        assert [left, right] == [side.tolist() for side in assign(table)]
