import json

import numpy as np
import pytest

pytest.importorskip("pandas")

from fineprint.contrast import passed, read_contrast


def test_a_pair_passes_when_the_real_change_scores_higher():
    rewordings, real_changes = [0.1, 0.8, 0.5], [0.9, 0.2, 0.5]
    assert passed(np.array(rewordings + real_changes)).tolist() == [1.0, 0.0, 0.5]


def test_rewordings_come_before_real_changes(tmp_path):
    row = {
        "number": 1,
        "category": "negation",
        "old": "We do not sell your data.",
        "same_meaning": "We don't sell your data.",
        "new_meaning": "We do sell your data.",
    }
    (tmp_path / "pairs.jsonl").write_text(json.dumps(row), encoding="utf-8")
    edits = read_contrast(tmp_path / "pairs.jsonl")
    assert edits.new.tolist() == ["We don't sell your data.", "We do sell your data."]
    assert edits.material.tolist() == [0, 1]
