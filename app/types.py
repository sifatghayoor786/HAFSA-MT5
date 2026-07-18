from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class Direction(str, Enum):
    DOWN = "DOWN"
    FLAT = "FLAT"
    UP = "UP"


@dataclass(slots=True)
class AgentOpinion:
    name: str
    p_down: float
    p_flat: float
    p_up: float
    confidence: float
    evidence: list[str] = field(default_factory=list)

    def normalized(self) -> "AgentOpinion":
        total = max(self.p_down + self.p_flat + self.p_up, 1e-12)
        self.p_down /= total
        self.p_flat /= total
        self.p_up /= total
        self.confidence = min(max(float(self.confidence), 0.0), 1.0)
        return self


@dataclass(slots=True)
class Signal:
    symbol: str
    timeframe: str
    bar_time: datetime
    direction: Direction
    confidence: float
    p_down: float
    p_flat: float
    p_up: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    threshold_used: float
    model_version: str
    reasons: list[str]
    agent_payload: dict[str, Any]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    id: int | None = None


@dataclass(slots=True)
class ModelMetrics:
    symbol: str
    timeframe: str
    samples: int
    balanced_accuracy: float
    log_loss: float
    up_precision: float
    down_precision: float
    trained_at: datetime
    version: str
