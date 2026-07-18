"""Cross-market intelligence.

The scanner analyzes many symbols every cycle. This module pools those live
observations into per-currency strength readings (USD, EUR, JPY, XAU, BTC, ...)
so each individual pair is judged with knowledge of the whole scanned market,
not in isolation. Strengths are volatility-normalized relative returns computed
fresh from broker candles each cycle — there is no stored pattern table.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from app.types import AgentOpinion

log = logging.getLogger(__name__)

_SYMBOL_RE = re.compile(r"^[A-Z0-9]{6,7}$")


def split_pair(symbol: str) -> tuple[str, str] | None:
    """EURUSD -> (EUR, USD); XAUUSD -> (XAU, USD); BTCUSD -> (BTC, USD)."""
    compact = symbol.replace("/", "").upper()
    if not _SYMBOL_RE.match(compact) or len(compact) < 6:
        return None
    return compact[:3], compact[3:6]


@dataclass(slots=True)
class SymbolSnapshot:
    symbol: str
    timeframe: str
    bar_time: pd.Timestamp
    ret_fast: float   # mean 1-bar return over the last 5 closed bars
    ret_slow: float   # mean 1-bar return over the last 20 closed bars
    atr_pct: float    # ATR relative to price, for volatility normalization


class MarketContext:
    """Rolling snapshot of every scanned market, refreshed each scan cycle."""

    def __init__(self, max_age_bars: int = 30):
        self.max_age_bars = max_age_bars
        self._snapshots: dict[tuple[str, str], SymbolSnapshot] = {}

    def update(self, symbol: str, timeframe: str, features: pd.DataFrame) -> None:
        try:
            returns = features["return_1"].tail(20)
            snap = SymbolSnapshot(
                symbol=symbol,
                timeframe=timeframe,
                bar_time=pd.Timestamp(features["time"].iloc[-1]),
                ret_fast=float(np.nan_to_num(returns.tail(5).mean(), nan=0.0)),
                ret_slow=float(np.nan_to_num(returns.mean(), nan=0.0)),
                atr_pct=float(np.nan_to_num(features["atr_pct"].iloc[-1], nan=0.0)),
            )
        except (KeyError, IndexError):
            return
        self._snapshots[(symbol, timeframe)] = snap

    def snapshots(self, timeframe: str) -> list[SymbolSnapshot]:
        return [s for (sym, tf), s in self._snapshots.items() if tf == timeframe]

    def currency_strength(self, timeframe: str) -> dict[str, float]:
        """Vol-normalized momentum of each currency across every scanned pair."""
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for snap in self.snapshots(timeframe):
            pair = split_pair(snap.symbol)
            if pair is None:
                continue
            base, quote = pair
            momentum = 0.6 * snap.ret_fast + 0.4 * snap.ret_slow
            normalized = float(np.clip(momentum / max(snap.atr_pct, 1e-6), -3.0, 3.0))
            totals[base] = totals.get(base, 0.0) + normalized
            counts[base] = counts.get(base, 0) + 1
            totals[quote] = totals.get(quote, 0.0) - normalized
            counts[quote] = counts.get(quote, 0) + 1
        return {ccy: totals[ccy] / counts[ccy] for ccy in totals}

    def summary(self) -> dict[str, dict[str, float]]:
        timeframes = {tf for (_, tf) in self._snapshots}
        return {tf: {c: round(v, 4) for c, v in self.currency_strength(tf).items()} for tf in timeframes}


class CurrencyStrengthAgent:
    """Judges a pair by the live strength differential of its two currencies."""

    name = "cross_market_flow"

    def __init__(self, context: MarketContext, min_pairs: int = 4):
        self.context = context
        self.min_pairs = min_pairs

    def opine(self, symbol: str, timeframe: str) -> AgentOpinion:
        strengths = self.context.currency_strength(timeframe)
        pair = split_pair(symbol)
        contributing = len(self.context.snapshots(timeframe))
        if pair is None or contributing < self.min_pairs or len(strengths) < 3:
            return AgentOpinion(self.name, 1 / 3, 1 / 3, 1 / 3, 0.1,
                                [f"insufficient cross-market data ({contributing} pairs)"])
        base, quote = pair
        values = np.array(list(strengths.values()), dtype=float)
        spread = float(np.std(values))
        differential = strengths.get(base, 0.0) - strengths.get(quote, 0.0)
        score = float(np.clip(differential / max(spread, 1e-6), -3.0, 3.0)) * 0.8

        from app.agents import _opinion  # local import avoids a module cycle
        coverage = min(contributing / 8.0, 1.0)
        confidence = min(0.85, 0.2 + abs(score) * 0.18 + coverage * 0.25)
        ranked = sorted(strengths.items(), key=lambda kv: kv[1], reverse=True)
        evidence = [
            f"{base} strength={strengths.get(base, 0.0):+.2f}, {quote} strength={strengths.get(quote, 0.0):+.2f}",
            f"strongest={ranked[0][0]}{ranked[0][1]:+.2f}, weakest={ranked[-1][0]}{ranked[-1][1]:+.2f}",
            f"{contributing} live markets contributing",
        ]
        return _opinion(self.name, score, confidence, evidence)
