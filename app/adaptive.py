"""Live reliability learning.

Nothing in the ensemble carries a permanently fixed weight. Every agent and
every ML model gets a per-symbol/per-timeframe reliability score that is
updated from graded real outcomes in the SQLite ledger. New components start
at the uninformative prior (0.5) and only earn or lose influence through
observed hits and misses, with shrinkage so a handful of lucky grades cannot
dominate.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

from app.storage import Storage
from app.types import Direction

log = logging.getLogger(__name__)

PRIOR = 0.5
PRIOR_STRENGTH = 12.0


class ReliabilityTracker:
    def __init__(self, storage: Storage, alpha: float = 0.08):
        self.storage = storage
        self.alpha = alpha

    @staticmethod
    def shrunk(ewma: float, samples: int) -> float:
        """Blend observed accuracy toward the prior until enough live evidence exists."""
        weight = samples / (samples + PRIOR_STRENGTH)
        return float(PRIOR + weight * (ewma - PRIOR))

    def weights(self, symbol: str, timeframe: str) -> dict[str, float]:
        rows = self.storage.reliability(symbol, timeframe)
        return {name: self.shrunk(entry["ewma"], entry["samples"]) for name, entry in rows.items()}

    @staticmethod
    def _vote(p_down: float, p_flat: float, p_up: float) -> Direction:
        idx = int(np.argmax([p_down, p_flat, p_up]))
        return [Direction.DOWN, Direction.FLAT, Direction.UP][idx]

    def update_from_grade(self, record: dict[str, Any], realized: Direction) -> None:
        """Score every component's stored vote against what the market actually did."""
        if realized == Direction.FLAT:
            return
        try:
            payload = json.loads(record.get("agents_json") or "{}")
        except (TypeError, ValueError):
            return
        hits: dict[str, tuple[str, bool]] = {}
        for name, opinion in payload.items():
            if name in ("models", "blend") or not isinstance(opinion, dict):
                continue
            vote = self._vote(
                float(opinion.get("p_down", 1 / 3)),
                float(opinion.get("p_flat", 1 / 3)),
                float(opinion.get("p_up", 1 / 3)),
            )
            if vote == Direction.FLAT:
                continue  # no directional claim, nothing to score
            hits[name] = ("agent", vote == realized)
        for name, probs in (payload.get("models") or {}).items():
            if not isinstance(probs, (list, tuple)) or len(probs) != 3:
                continue
            vote = self._vote(float(probs[0]), float(probs[1]), float(probs[2]))
            if vote == Direction.FLAT:
                continue
            hits[f"model:{name}"] = ("model", vote == realized)
        if hits:
            self.storage.update_reliability(record["symbol"], record["timeframe"], hits, self.alpha)
