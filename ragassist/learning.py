from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RankWeights:
    # alpha blends vector vs bm25 in retrieval.
    alpha: float = 0.75


class LocalLearner:
    """Lightweight learning that tunes retrieval weights using user feedback.

    No LLM retraining. We adjust a small number of scalar parameters.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.weights = RankWeights()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        obj = json.loads(self.path.read_text(encoding="utf-8"))
        self.weights = RankWeights(**obj.get("weights", {}))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"weights": {"alpha": self.weights.alpha}}, indent=2),
            encoding="utf-8",
        )

    def record_feedback(self, *, helpful: bool) -> None:
        # Simple online update: if helpful, lean slightly more towards vector search;
        # if not helpful, lean slightly more towards BM25.
        step = 0.02
        if helpful:
            self.weights.alpha = min(0.95, self.weights.alpha + step)
        else:
            self.weights.alpha = max(0.30, self.weights.alpha - step)
        self.save()
