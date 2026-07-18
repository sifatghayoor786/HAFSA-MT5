from __future__ import annotations

import math
from dataclasses import dataclass

from app.config import RiskSettings
from app.types import Direction


@dataclass(slots=True)
class RiskPlan:
    allowed: bool
    reason: str
    volume: float
    stop_loss: float | None
    take_profit: float | None


class RiskManager:
    def __init__(self, settings: RiskSettings):
        self.settings = settings

    @staticmethod
    def _round_step(value: float, step: float) -> float:
        if step <= 0:
            return value
        return math.floor(value / step + 1e-9) * step

    def plan(
        self,
        direction: Direction,
        entry: float,
        atr: float,
        account: dict,
        symbol_info: dict,
        open_positions_total: int = 0,
        open_positions_symbol: int = 0,
        daily_loss_pct: float = 0.0,
    ) -> RiskPlan:
        if direction not in {Direction.UP, Direction.DOWN}:
            return RiskPlan(False, "neutral direction", 0.0, None, None)
        if open_positions_total >= self.settings.max_open_positions:
            return RiskPlan(False, "maximum open positions reached", 0.0, None, None)
        if open_positions_symbol >= self.settings.max_positions_per_symbol:
            return RiskPlan(False, "symbol already has an open position", 0.0, None, None)
        if daily_loss_pct >= self.settings.max_daily_loss_pct:
            return RiskPlan(False, "daily loss circuit breaker active", 0.0, None, None)
        if not math.isfinite(atr) or atr <= 0:
            return RiskPlan(False, "invalid ATR", 0.0, None, None)

        stop_distance = atr * self.settings.atr_stop_multiple
        tp_distance = stop_distance * self.settings.reward_risk_ratio
        if direction == Direction.UP:
            sl, tp = entry - stop_distance, entry + tp_distance
        else:
            sl, tp = entry + stop_distance, entry - tp_distance

        balance = float(account.get("balance", 0.0))
        risk_cash = max(balance * self.settings.risk_per_trade_pct / 100.0, 0.0)
        tick_value = float(symbol_info.get("trade_tick_value", 0.0))
        tick_size = float(symbol_info.get("trade_tick_size", 0.0))
        volume = self.settings.fixed_lot_fallback
        if tick_value > 0 and tick_size > 0 and stop_distance > 0 and risk_cash > 0:
            cash_per_lot = (stop_distance / tick_size) * tick_value
            if cash_per_lot > 0:
                volume = risk_cash / cash_per_lot

        vmin = float(symbol_info.get("volume_min", 0.01))
        vmax = float(symbol_info.get("volume_max", 100.0))
        vstep = float(symbol_info.get("volume_step", 0.01))
        volume = max(vmin, min(vmax, self._round_step(volume, vstep)))
        digits = int(symbol_info.get("digits", 5))
        return RiskPlan(True, "approved", round(volume, 8), round(sl, digits), round(tp, digits))
