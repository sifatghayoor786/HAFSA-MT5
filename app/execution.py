from __future__ import annotations

import logging
import os
from typing import Any

from app.connectors import MarketConnector
from app.types import Direction, Signal

log = logging.getLogger(__name__)


class Executor:
    def __init__(self, connector: MarketConnector, mode: str):
        self.connector = connector
        self.mode = mode.lower()
        valid = {"signal_only", "paper", "demo", "live"}
        if self.mode not in valid:
            raise ValueError(f"Unknown execution mode {mode}; choose {sorted(valid)}")
        if self.mode == "live" and os.getenv("ALLOW_LIVE_TRADING") != "I_UNDERSTAND_THE_RISK":
            raise RuntimeError(
                "Live mode is locked. Set ALLOW_LIVE_TRADING=I_UNDERSTAND_THE_RISK only after demo validation."
            )

    def execute(self, signal: Signal, volume: float) -> dict[str, Any]:
        if self.mode == "signal_only":
            return {"status": "SIGNAL_ONLY", "sent": False}
        if self.mode == "paper":
            return {
                "status": "PAPER_OPEN",
                "sent": False,
                "symbol": signal.symbol,
                "side": "BUY" if signal.direction == Direction.UP else "SELL",
                "volume": volume,
                "entry": signal.entry_price,
                "sl": signal.stop_loss,
                "tp": signal.take_profit,
            }

        side = "BUY" if signal.direction == Direction.UP else "SELL"
        result = self.connector.place_market_order(
            symbol=signal.symbol,
            side=side,
            volume=volume,
            sl=signal.stop_loss,
            tp=signal.take_profit,
            deviation=20,
            magic=260718,
            comment=f"AETHER_{signal.timeframe}_{signal.confidence:.2f}",
        )
        log.info("Order response %s %s: %s", signal.symbol, side, result)
        return {"status": f"{self.mode.upper()}_ORDER", "sent": True, "response": result}
