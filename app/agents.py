from __future__ import annotations

import math
from dataclasses import asdict
from typing import Iterable

import numpy as np
import pandas as pd

from app.types import AgentOpinion


def _softmax3(down: float, flat: float, up: float, temperature: float = 1.0) -> tuple[float, float, float]:
    vals = np.array([down, flat, up], dtype=float) / max(temperature, 1e-6)
    vals -= vals.max()
    probs = np.exp(vals)
    probs /= probs.sum()
    return float(probs[0]), float(probs[1]), float(probs[2])


def _opinion(name: str, directional_score: float, confidence: float, evidence: list[str], flat_bias: float = 0.0) -> AgentOpinion:
    score = float(np.clip(directional_score, -3.0, 3.0))
    down, flat, up = _softmax3(-score, 0.45 + flat_bias, score, temperature=0.9)
    return AgentOpinion(name, down, flat, up, float(np.clip(confidence, 0, 1)), evidence).normalized()


class CandleAgent:
    name = "candle_behavior"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        score = 1.25 * float(row.get("body_ratio", 0))
        score += 0.65 * (float(row.get("lower_wick_ratio", 0)) - float(row.get("upper_wick_ratio", 0)))
        score += 0.55 * float(row.get("bull_engulf", 0)) - 0.55 * float(row.get("bear_engulf", 0))
        score += 0.35 * float(row.get("hammer_like", 0)) - 0.35 * float(row.get("shooting_star_like", 0))
        flat = 0.65 if float(row.get("doji", 0)) else 0.0
        confidence = min(0.9, 0.35 + abs(score) * 0.22 + float(row.get("range_atr", 1)) * 0.08)
        evidence = [
            f"body/range={row.get('body_ratio', 0):.2f}",
            f"upper/lower wick={row.get('upper_wick_ratio', 0):.2f}/{row.get('lower_wick_ratio', 0):.2f}",
        ]
        return _opinion(self.name, score, confidence, evidence, flat_bias=flat)


class StructureAgent:
    name = "market_structure"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        score = 0.85 * float(row.get("ema_spread_atr", 0))
        score += 0.65 * float(row.get("slope_20", 0)) * 1000
        score += 0.4 * float(row.get("slope_50", 0)) * 1000
        score += 0.5 * max(float(row.get("breakout_up_20", 0)), 0)
        score -= 0.5 * max(float(row.get("breakout_down_20", 0)), 0)
        efficiency = float(np.nan_to_num(row.get("efficiency_30", 0), nan=0.0))
        confidence = min(0.92, 0.3 + abs(score) * 0.22 + efficiency * 0.35)
        evidence = [
            f"EMA spread/ATR={row.get('ema_spread_atr', 0):.2f}",
            f"range position={row.get('position_in_range_20', 0.5):.2f}",
            f"trend efficiency={efficiency:.2f}",
        ]
        return _opinion(self.name, score, confidence, evidence)


class MomentumAgent:
    name = "momentum_flow"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        score = 95 * float(row.get("return_1", 0))
        score += 55 * float(row.get("return_3", 0))
        score += 35 * float(row.get("return_5", 0))
        score += 1.1 * (float(row.get("rsi_14", 0.5)) - 0.5)
        score += 55 * float(row.get("acceleration", 0))
        volume_quality = min(abs(float(np.nan_to_num(row.get("volume_z_20", 0), nan=0))), 2) / 2
        confidence = min(0.9, 0.3 + abs(score) * 0.25 + volume_quality * 0.2)
        evidence = [
            f"1/3/5 returns={row.get('return_1', 0):.5f}/{row.get('return_3', 0):.5f}/{row.get('return_5', 0):.5f}",
            f"RSI percentile={row.get('rsi_14', 0.5):.2f}",
            f"volume z={row.get('volume_z_20', 0):.2f}",
        ]
        return _opinion(self.name, score, confidence, evidence)


class VolatilityAgent:
    name = "volatility_regime"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        atr_pct = float(np.nan_to_num(row.get("atr_pct", 0), nan=0))
        range_atr = float(np.nan_to_num(row.get("range_atr", 1), nan=1))
        spread_norm = float(np.nan_to_num(row.get("spread_norm", 1), nan=1))
        direction = float(row.get("body_ratio", 0)) * min(range_atr, 2.5)
        healthy = 1.0 if 0.45 <= range_atr <= 2.4 and spread_norm <= 1.8 else 0.25
        confidence = min(0.85, 0.25 + healthy * 0.35 + min(atr_pct * 500, 0.2))
        flat_bias = 1.0 if range_atr < 0.55 or spread_norm > 2.0 else 0.0
        evidence = [f"ATR%={atr_pct:.5f}", f"range/ATR={range_atr:.2f}", f"spread norm={spread_norm:.2f}"]
        return _opinion(self.name, direction * 0.7, confidence, evidence, flat_bias=flat_bias)


class MeanReversionAgent:
    name = "mean_reversion"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        d20 = float(np.nan_to_num(row.get("distance_ma_20", 0), nan=0))
        pos = float(np.nan_to_num(row.get("position_in_range_20", 0.5), nan=0.5))
        efficiency = float(np.nan_to_num(row.get("efficiency_10", 0.5), nan=0.5))
        score = -0.65 * d20 - 0.45 * (pos - 0.5) * 2
        confidence = min(0.8, 0.25 + abs(score) * 0.2 + (1 - min(efficiency, 1)) * 0.25)
        evidence = [f"z-distance MA20={d20:.2f}", f"range position={pos:.2f}", f"efficiency10={efficiency:.2f}"]
        return _opinion(self.name, score, confidence, evidence)


class PatternMemoryAgent:
    name = "pattern_memory"

    def analyze(self, row: pd.Series, history: pd.DataFrame) -> AgentOpinion:
        cols = [c for c in [
            "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "return_1", "return_3",
            "range_atr", "rsi_14", "ema_spread_atr", "position_in_range_20", "volume_z_20"
        ] if c in history.columns]
        if len(history) < 250 or not cols or "target" not in history.columns:
            return AgentOpinion(self.name, 1/3, 1/3, 1/3, 0.1, ["insufficient pattern memory"])

        base = history.iloc[:-1].dropna(subset=cols + ["target"]).tail(1800)
        if len(base) < 100:
            return AgentOpinion(self.name, 1/3, 1/3, 1/3, 0.1, ["insufficient clean analogues"])

        med = base[cols].median()
        scale = (base[cols].quantile(0.75) - base[cols].quantile(0.25)).replace(0, 1.0)
        query_values = pd.to_numeric(row[cols], errors="coerce").astype(float)
        query = ((query_values - med) / scale).fillna(0.0).to_numpy(dtype=float)
        matrix = ((base[cols] - med) / scale).fillna(0).to_numpy(dtype=float)
        dist = np.sqrt(np.mean((matrix - query) ** 2, axis=1))
        k = min(80, max(25, int(math.sqrt(len(base)) * 2)))
        idx = np.argpartition(dist, k - 1)[:k]
        selected = base.iloc[idx]
        weights = 1 / (dist[idx] + 0.08)
        counts = np.array([
            weights[selected["target"].to_numpy() == 0].sum(),
            weights[selected["target"].to_numpy() == 1].sum(),
            weights[selected["target"].to_numpy() == 2].sum(),
        ]) + 1.0
        probs = counts / counts.sum()
        concentration = float(probs.max() - 1/3)
        quality = float(1 / (1 + np.mean(dist[idx])))
        confidence = min(0.88, 0.25 + concentration * 1.3 + quality * 0.25)
        evidence = [f"nearest analogues={k}", f"mean distance={np.mean(dist[idx]):.2f}", f"analogue probs={probs.round(3).tolist()}"]
        return AgentOpinion(self.name, float(probs[0]), float(probs[1]), float(probs[2]), confidence, evidence).normalized()


class AgentCouncil:
    """Evidence agents propose; they do not decide.

    Each agent turns raw price behaviour into a probabilistic opinion. How much
    any opinion counts is NOT fixed here — the engine weights every agent by its
    live graded accuracy for that symbol/timeframe (see app.adaptive), so an
    agent that keeps being wrong on a market automatically loses influence there.
    """

    def __init__(self, context_agent=None):
        self.agents = [CandleAgent(), StructureAgent(), MomentumAgent(), VolatilityAgent(), MeanReversionAgent(), PatternMemoryAgent()]
        self.context_agent = context_agent

    def analyze(self, features: pd.DataFrame, symbol: str | None = None, timeframe: str | None = None) -> list[AgentOpinion]:
        row = features.iloc[-1]
        opinions = [agent.analyze(row, features) for agent in self.agents]
        if self.context_agent is not None and symbol and timeframe:
            opinions.append(self.context_agent.opine(symbol, timeframe))
        return opinions

    @staticmethod
    def payload(opinions: Iterable[AgentOpinion]) -> dict:
        return {op.name: asdict(op) for op in opinions}
