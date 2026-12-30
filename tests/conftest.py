import numpy as np
import pytest

from fineprint.encoding import EditText
from fineprint.outputs import AI, MATERIAL, POSSIBLE


class KeywordScorer:
    """Stands in for the trained model: arbitration matters, and a refund might."""

    def __init__(self) -> None:
        self.outputs = [MATERIAL, *AI, "topic:Arbitration"]
        self.thresholds = {MATERIAL: 0.5, POSSIBLE: 0.3, **dict.fromkeys(AI, 0.5)}

    def __call__(self, edits: list[EditText]) -> dict[str, np.ndarray]:
        texts = [(edit.old + edit.new).lower() for edit in edits]
        hits = np.array(["arbitration" in text for text in texts], float)
        refunds = np.array(["refund" in text for text in texts], float)
        score = 0.1 + 0.8 * hits
        return {
            MATERIAL: np.maximum(score, 0.4 * refunds),
            **{name: np.zeros(len(edits)) for name in AI},
            "ai:permits": np.array(["train our models" in text for text in texts], float),
            "topic:Arbitration": score,
        }


@pytest.fixture
def scorer() -> KeywordScorer:
    return KeywordScorer()
