import numpy as np
import pandas as pd

from app.features import build_features, feature_columns


def sample(n=300):
    rng = np.random.default_rng(7)
    close = 1.1 + np.cumsum(rng.normal(0, 0.0002, n))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0.00015, 0.00005, n))
    return pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) + wick,
        "low": np.minimum(open_, close) - wick, "close": close,
        "tick_volume": rng.integers(100, 1000, n), "spread": 12, "real_volume": 0,
    })


def test_features_no_infinite_values():
    frame = build_features(sample())
    cols = feature_columns(frame)
    assert len(cols) > 30
    assert not np.isinf(frame[cols].to_numpy(dtype=float)).any()
    assert set(frame["target"].dropna().unique()).issubset({0, 1, 2})


def test_target_undefined_where_future_unknown():
    horizon = 3
    frame = build_features(sample(), horizon=horizon)
    assert frame["target"].tail(horizon).isna().all()
    assert frame["target"].iloc[-horizon - 1] in (0, 1, 2)
