import numpy as np
import pandas as pd

from app.context import CurrencyStrengthAgent, MarketContext, split_pair
from app.features import build_features
from tests.test_features import sample


def test_split_pair():
    assert split_pair("EURUSD") == ("EUR", "USD")
    assert split_pair("XAUUSD") == ("XAU", "USD")
    assert split_pair("BTCUSD") == ("BTC", "USD")
    assert split_pair("??") is None


def trending_features(direction: float, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(int(abs(direction * 1000)) + 3)
    drift = direction * 0.0004
    close = 1.1 + np.cumsum(rng.normal(drift, 0.0002, n))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0.00015, 0.00005, n))
    frame = pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) + wick,
        "low": np.minimum(open_, close) - wick, "close": close,
        "tick_volume": rng.integers(100, 1000, n), "spread": 12, "real_volume": 0,
    })
    return build_features(frame)


def test_currency_strength_reflects_relative_moves():
    context = MarketContext()
    # EUR rising against USD everywhere it appears; USD falling broadly.
    context.update("EURUSD", "M1", trending_features(+1.0))
    context.update("GBPUSD", "M1", trending_features(+0.5))
    context.update("AUDUSD", "M1", trending_features(+0.5))
    context.update("EURJPY", "M1", trending_features(+0.8))
    context.update("USDJPY", "M1", trending_features(-0.5))
    strengths = context.currency_strength("M1")
    assert strengths["EUR"] > strengths["USD"]

    agent = CurrencyStrengthAgent(context, min_pairs=4)
    opinion = agent.opine("EURUSD", "M1")
    assert opinion.p_up > opinion.p_down
    assert 0 < opinion.confidence <= 1


def test_agent_neutral_without_enough_markets():
    context = MarketContext()
    context.update("EURUSD", "M1", trending_features(+1.0))
    agent = CurrencyStrengthAgent(context, min_pairs=4)
    opinion = agent.opine("EURUSD", "M1")
    assert abs(opinion.p_up - opinion.p_down) < 1e-9
    assert opinion.confidence <= 0.15
