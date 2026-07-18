from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.adaptive import ReliabilityTracker
from app.agents import AgentCouncil
from app.config import Settings
from app.connectors import MarketConnector
from app.context import CurrencyStrengthAgent, MarketContext
from app.execution import Executor
from app.features import build_features
from app.model import AdaptiveModel, ModelBundle
from app.risk import RiskManager
from app.storage import Storage
from app.types import Direction, Signal

log = logging.getLogger(__name__)

TIMEFRAME_MINUTES = {
    "M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5, "M6": 6,
    "M10": 10, "M12": 12, "M15": 15, "M20": 20, "M30": 30,
    "H1": 60, "H2": 120, "H4": 240, "D1": 1440,
}


class FrequencyController:
    """Adjusts the threshold gently; it never crosses the configured quality floor."""

    def __init__(self, base: float, floor: float, target_per_hour: float):
        self.base = base
        self.floor = floor
        self.target = target_per_hour

    def threshold(self, recent_count: int) -> float:
        if self.target <= 0:
            return self.base
        deficit = max(self.target - recent_count, 0) / self.target
        surplus = max(recent_count - self.target, 0) / self.target
        adjusted = self.base - min(0.045, deficit * 0.035) + min(0.04, surplus * 0.025)
        return float(np.clip(adjusted, self.floor, 0.88))


class AetherEngine:
    def __init__(self, settings: Settings, connector: MarketConnector):
        self.settings = settings
        self.connector = connector
        self.storage = Storage(settings.database_path)
        self.models = AdaptiveModel(settings.model_dir)
        self.reliability = ReliabilityTracker(self.storage)
        self.market_context = MarketContext()
        self.council = AgentCouncil(context_agent=CurrencyStrengthAgent(self.market_context))
        self.risk = RiskManager(settings.risk)
        self.executor = Executor(connector, settings.engine.mode)
        self.frequency = FrequencyController(
            settings.signal.min_confidence,
            settings.signal.hard_confidence_floor,
            settings.signal.target_signals_per_hour,
        )
        self.last_seen: dict[tuple[str, str], pd.Timestamp] = {}
        self.running = False

    def connect(self) -> None:
        self.connector.connect()
        account = self.connector.account_info()
        self.storage.set_state("connection", {"connected": True, "account": account})

    def shutdown(self) -> None:
        self.running = False
        self.connector.shutdown()
        self.storage.set_state("connection", {"connected": False})

    def _recent_signal_count(self) -> int:
        since = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        return len(self.storage.signals_since(since))

    def _spread_limit(self, symbol: str) -> float:
        limits = self.settings.signal.max_spread_points
        return float(limits.get(symbol, limits.get("default", math.inf)))

    def _cooldown_ok(self, symbol: str, timeframe: str, bar_time: pd.Timestamp) -> bool:
        last = self.storage.last_signal(symbol, timeframe)
        if not last:
            return True
        minutes = TIMEFRAME_MINUTES.get(timeframe, 1) * self.settings.signal.cooldown_bars
        last_bar = pd.Timestamp(last["bar_time"])
        return bar_time >= last_bar + pd.Timedelta(minutes=minutes)

    def _need_train(self, bundle: ModelBundle | None, rows: int) -> bool:
        if bundle is None:
            return True
        return rows - bundle.trained_rows >= self.settings.engine.retrain_every_bars

    def _daily_loss_pct(self, account: dict) -> float:
        """Percent drawdown of equity versus the balance anchored at UTC day start."""
        today = datetime.now(timezone.utc).date().isoformat()
        anchor = self.storage.get_state("day_anchor")
        balance = float(account.get("balance", 0.0))
        equity = float(account.get("equity", balance))
        if not anchor or anchor.get("date") != today:
            anchor = {"date": today, "balance": balance}
            self.storage.set_state("day_anchor", anchor)
        start = float(anchor.get("balance", 0.0))
        if start <= 0:
            return 0.0
        return max(0.0, (start - equity) / start * 100.0)

    def _combine(
        self,
        symbol: str,
        timeframe: str,
        per_model: dict[str, list[float]],
        model_weights_valid: dict[str, float],
        opinions: list,
        metrics_quality: float,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Blend evidence using weights LEARNED from graded live outcomes.

        No component has a permanent hardcoded weight: each agent and each ML
        model earns influence per symbol/timeframe from its observed hit rate
        in the ledger (shrunk toward 0.5 until enough grades exist).
        """
        learned = self.reliability.weights(symbol, timeframe)

        # Agents: weight = live edge over coin-flip x stated confidence.
        agent_matrix = np.array([[o.p_down, o.p_flat, o.p_up] for o in opinions], dtype=float)
        agent_weights = np.array([
            max(learned.get(o.name, 0.5) - 0.35, 0.03) * max(o.confidence, 0.05)
            for o in opinions
        ], dtype=float)
        agent_weights /= agent_weights.sum()
        agents = np.average(agent_matrix, axis=0, weights=agent_weights)

        # Models: validation quality x live reliability, renormalized.
        model_names = list(per_model.keys())
        raw_model_w = np.array([
            max(model_weights_valid.get(name, 1e-3), 1e-3)
            * max(learned.get(f"model:{name}", 0.5) - 0.35, 0.03)
            for name in model_names
        ], dtype=float)
        raw_model_w /= raw_model_w.sum()
        model_probs = np.zeros(3, dtype=float)
        for name, w in zip(model_names, raw_model_w):
            model_probs += np.array(per_model[name], dtype=float) * w
        model_probs /= model_probs.sum()

        # Model-vs-agent split adapts to validation quality AND live model accuracy.
        live_model_rel = float(np.mean([learned.get(f"model:{n}", 0.5) for n in model_names]))
        model_weight = float(np.clip(
            0.45 + (metrics_quality - 0.33) * 0.45 + (live_model_rel - 0.5) * 0.5,
            0.35, 0.75,
        ))
        agent_weight = 1.0 - model_weight
        combined = model_probs * model_weight + agents * agent_weight

        # Penalize disagreement. This suppresses confident-looking guesses when subsystems conflict.
        directional_votes = np.argmax(np.vstack([model_probs, agent_matrix]), axis=1)
        agreement = float(np.max(np.bincount(directional_votes, minlength=3)) / len(directional_votes))
        if agreement < 0.58:
            combined = combined * 0.86 + np.array([1/3, 1/3, 1/3]) * 0.14
        combined /= combined.sum()
        return combined, {
            "model_weight": model_weight,
            "agent_weight": agent_weight,
            "agreement": agreement,
            "live_model_reliability": live_model_rel,
        }

    def analyze_market(self, symbol: str, timeframe: str) -> Signal | None:
        raw = self.connector.rates(
            symbol, timeframe, self.settings.engine.history_bars,
            closed_only=self.settings.engine.closed_bars_only,
        )
        if len(raw) < self.settings.engine.min_train_bars:
            log.warning("%s %s skipped: only %d bars", symbol, timeframe, len(raw))
            return None
        bar_time = pd.Timestamp(raw["time"].iloc[-1])
        key = (symbol, timeframe)
        if self.last_seen.get(key) == bar_time:
            return None
        self.last_seen[key] = bar_time

        features = build_features(raw, horizon=self.settings.engine.prediction_horizon_bars, include_target=True)
        trainable = features.iloc[:-self.settings.engine.prediction_horizon_bars].copy()
        bundle = self.models.load(symbol, timeframe)
        if self._need_train(bundle, len(trainable)):
            bundle = self.models.train(symbol, timeframe, trainable, self.settings.engine.min_train_bars)
            self.storage.save_metrics(bundle.metrics)
        assert bundle is not None

        # Publish this market's live state so every other pair's decision can use it.
        self.market_context.update(symbol, timeframe, features)

        latest = features.tail(1)
        model_probs, per_model = self.models.predict(bundle, latest)
        opinions = self.council.analyze(features, symbol, timeframe)
        combined, blend = self._combine(
            symbol, timeframe, per_model, bundle.model_weights, opinions, bundle.metrics.balanced_accuracy,
        )
        direction_idx = int(np.argmax(combined))
        direction = [Direction.DOWN, Direction.FLAT, Direction.UP][direction_idx]
        confidence = float(combined[direction_idx])

        symbol_info = self.connector.symbol_info(symbol)
        spread = float(symbol_info.get("spread_points", math.inf))
        recent_count = self._recent_signal_count()
        threshold = self.frequency.threshold(recent_count)

        reasons = [
            f"ensemble probabilities DOWN/FLAT/UP={combined[0]:.3f}/{combined[1]:.3f}/{combined[2]:.3f}",
            f"agent-model agreement={blend['agreement']:.2f}",
            f"validation balanced accuracy={bundle.metrics.balanced_accuracy:.3f}",
            f"spread={spread:.1f} points (limit {self._spread_limit(symbol):.1f})",
        ]
        strongest = sorted(opinions, key=lambda o: o.confidence, reverse=True)[:3]
        reasons.extend([f"{o.name}: {', '.join(o.evidence[:2])}" for o in strongest])

        if direction == Direction.FLAT:
            return None
        if float(combined[1]) >= self.settings.signal.neutral_probability:
            return None
        if confidence < threshold:
            return None
        if recent_count >= self.settings.signal.max_signals_per_hour:
            return None
        if spread > self._spread_limit(symbol):
            return None
        if not self._cooldown_ok(symbol, timeframe, bar_time):
            return None

        entry = float(raw["close"].iloc[-1])
        atr = float(features["atr_14"].iloc[-1])
        account = self.connector.account_info()
        open_total = self.connector.open_positions()
        open_symbol = self.connector.open_positions(symbol)
        plan = self.risk.plan(
            direction, entry, atr, account, symbol_info,
            open_positions_total=len(open_total),
            open_positions_symbol=len(open_symbol),
            daily_loss_pct=self._daily_loss_pct(account),
        )
        if not plan.allowed:
            log.info("Risk rejected %s %s: %s", symbol, timeframe, plan.reason)
            return None

        payload = self.council.payload(opinions)
        payload["models"] = per_model
        payload["blend"] = blend
        signal = Signal(
            symbol=symbol,
            timeframe=timeframe,
            bar_time=bar_time.to_pydatetime(),
            direction=direction,
            confidence=confidence,
            p_down=float(combined[0]),
            p_flat=float(combined[1]),
            p_up=float(combined[2]),
            entry_price=entry,
            stop_loss=plan.stop_loss,
            take_profit=plan.take_profit,
            threshold_used=threshold,
            model_version=bundle.metrics.version,
            reasons=reasons,
            agent_payload=payload,
        )
        execution = self.executor.execute(signal, plan.volume)
        signal_id = self.storage.save_signal(signal, self.settings.engine.mode, execution)
        if signal_id:
            signal.id = signal_id
            log.warning(
                "SIGNAL %s %s %s confidence=%.3f entry=%s SL=%s TP=%s",
                symbol, timeframe, direction.value, confidence, entry, plan.stop_loss, plan.take_profit,
            )
        return signal if signal_id else None

    GRADE_EXPIRY_HOURS = 72

    def grade_outcomes(self) -> int:
        graded = 0
        now = datetime.now(timezone.utc)
        horizon = self.settings.engine.prediction_horizon_bars
        for record in self.storage.ungraded_signals():
            try:
                symbol, timeframe = record["symbol"], record["timeframe"]
                signal_time = pd.Timestamp(record["bar_time"])
                age_minutes = max((now - signal_time.to_pydatetime()).total_seconds() / 60.0, 0.0)
                tf_minutes = TIMEFRAME_MINUTES.get(timeframe, 1)
                # Fetch enough closed bars to reach back past the signal bar,
                # otherwise older signals could never be graded.
                bars_needed = int(min(max(age_minutes / tf_minutes + horizon + 5, 20), 3000))
                raw = self.connector.rates(symbol, timeframe, bars_needed, closed_only=True)
                later = raw[pd.to_datetime(raw["time"], utc=True) > signal_time]
                if len(later) < horizon:
                    if age_minutes > self.GRADE_EXPIRY_HOURS * 60:
                        self.storage.grade_signal(int(record["id"]), "EXPIRED", 0.0)
                    continue
                exit_price = float(later["close"].iloc[horizon - 1])
                entry = float(record["entry_price"])
                raw_return = (exit_price - entry) / max(abs(entry), 1e-12)
                signed = raw_return if record["direction"] == "UP" else -raw_return
                if abs(signed) < 1e-10:
                    outcome = "FLAT"
                else:
                    outcome = "WIN" if signed > 0 else "LOSS"
                self.storage.grade_signal(int(record["id"]), outcome, signed)
                # Feed the real result back: every agent/model that voted on this
                # signal has its live reliability updated for this market.
                if abs(raw_return) < 1e-10:
                    realized = Direction.FLAT
                else:
                    realized = Direction.UP if raw_return > 0 else Direction.DOWN
                self.reliability.update_from_grade(record, realized)
                graded += 1
            except Exception:
                log.exception("Failed grading signal id=%s", record.get("id"))
        return graded

    def scan_once(self) -> list[Signal]:
        signals: list[Signal] = []
        errors: list[str] = []
        for timeframe in self.settings.engine.timeframes:
            for symbol in self.settings.engine.symbols:
                try:
                    signal = self.analyze_market(symbol, timeframe)
                    if signal:
                        signals.append(signal)
                except Exception as exc:
                    errors.append(f"{symbol} {timeframe}: {exc}")
                    log.exception("Scan failed for %s %s", symbol, timeframe)
        graded = self.grade_outcomes()
        self.storage.set_state("market_context", self.market_context.summary())
        self.storage.set_state("engine", {
            "running": self.running,
            "mode": self.settings.engine.mode,
            "last_scan": datetime.now(timezone.utc).isoformat(),
            "signals_this_scan": len(signals),
            "graded_this_scan": graded,
            "errors": errors[-10:],
            "symbols": self.settings.engine.symbols,
            "timeframes": self.settings.engine.timeframes,
        })
        return signals

    def run_forever(self) -> None:
        self.running = True
        self.storage.set_state("engine", {"running": True, "mode": self.settings.engine.mode})
        try:
            while self.running:
                self.scan_once()
                time.sleep(self.settings.engine.poll_seconds)
        finally:
            self.shutdown()
