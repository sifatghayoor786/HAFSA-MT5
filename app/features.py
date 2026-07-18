from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def _slope(series: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype=float)
    x = x - x.mean()
    denom = float(np.sum(x * x))

    def calc(values: np.ndarray) -> float:
        y = values - values.mean()
        return float(np.sum(x * y) / (denom + EPS))

    return series.rolling(window).apply(calc, raw=True)


def build_features(df: pd.DataFrame, horizon: int = 1, include_target: bool = True) -> pd.DataFrame:
    required = {"time", "open", "high", "low", "close", "tick_volume", "spread"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")

    x = df.copy().sort_values("time").reset_index(drop=True)
    o, h, l, c = x["open"], x["high"], x["low"], x["close"]
    rng = (h - l).clip(lower=EPS)
    body = c - o
    abs_body = body.abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    prev_close = c.shift(1)
    true_range = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)

    x["return_1"] = c.pct_change(1)
    x["return_2"] = c.pct_change(2)
    x["return_3"] = c.pct_change(3)
    x["return_5"] = c.pct_change(5)
    x["log_return_1"] = np.log(c.clip(lower=EPS)).diff()
    x["body_ratio"] = body / rng
    x["abs_body_ratio"] = abs_body / rng
    x["upper_wick_ratio"] = upper / rng
    x["lower_wick_ratio"] = lower / rng
    x["close_location"] = (c - l) / rng
    x["open_location"] = (o - l) / rng
    x["gap_atr_raw"] = o - prev_close
    x["inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    x["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
    x["bull_engulf"] = ((c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))).astype(float)
    x["bear_engulf"] = ((c < o) & (c.shift(1) > o.shift(1)) & (o >= c.shift(1)) & (c <= o.shift(1))).astype(float)
    x["doji"] = (abs_body / rng < 0.12).astype(float)
    x["hammer_like"] = ((lower / rng > 0.55) & (upper / rng < 0.2)).astype(float)
    x["shooting_star_like"] = ((upper / rng > 0.55) & (lower / rng < 0.2)).astype(float)

    for w in (5, 10, 14, 20, 50, 100):
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        x[f"distance_ma_{w}"] = _safe_div(c - ma, std + EPS)
        x[f"range_mean_{w}"] = _safe_div(rng, rng.rolling(w).mean())
        x[f"return_std_{w}"] = x["return_1"].rolling(w).std()
        x[f"slope_{w}"] = _safe_div(_slope(c, w), c.rolling(w).mean())
        x[f"volume_z_{w}"] = _safe_div(x["tick_volume"] - x["tick_volume"].rolling(w).mean(), x["tick_volume"].rolling(w).std() + EPS)

    x["atr_14"] = true_range.rolling(14).mean()
    x["atr_pct"] = _safe_div(x["atr_14"], c)
    x["gap_atr"] = _safe_div(x["gap_atr_raw"], x["atr_14"])
    x["range_atr"] = _safe_div(rng, x["atr_14"])
    x["efficiency_10"] = _safe_div((c - c.shift(10)).abs(), c.diff().abs().rolling(10).sum())
    x["efficiency_30"] = _safe_div((c - c.shift(30)).abs(), c.diff().abs().rolling(30).sum())

    rolling_high = h.shift(1).rolling(20).max()
    rolling_low = l.shift(1).rolling(20).min()
    x["breakout_up_20"] = _safe_div(c - rolling_high, x["atr_14"])
    x["breakout_down_20"] = _safe_div(rolling_low - c, x["atr_14"])
    x["position_in_range_20"] = _safe_div(c - rolling_low, rolling_high - rolling_low)

    up = c.diff().clip(lower=0)
    down = -c.diff().clip(upper=0)
    rs = _safe_div(up.rolling(14).mean(), down.rolling(14).mean() + EPS)
    x["rsi_14"] = 1.0 - (1.0 / (1.0 + rs))

    ema_fast = c.ewm(span=8, adjust=False).mean()
    ema_slow = c.ewm(span=21, adjust=False).mean()
    x["ema_spread_atr"] = _safe_div(ema_fast - ema_slow, x["atr_14"])
    x["acceleration"] = x["return_1"] - x["return_1"].shift(1)
    x["spread_norm"] = _safe_div(x["spread"], x["spread"].rolling(50).median())

    hour = pd.to_datetime(x["time"], utc=True).dt.hour
    dow = pd.to_datetime(x["time"], utc=True).dt.dayofweek
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    x["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    x["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    if include_target:
        future = c.shift(-horizon)
        move = future - c
        neutral_band = x["atr_14"] * 0.08
        x["target"] = np.select(
            [move < -neutral_band, move > neutral_band],
            [0, 2],
            default=1,
        ).astype(float)
        # The final `horizon` rows have no future close yet; without this they
        # would silently be labeled FLAT and could poison training.
        x.loc[x.index[-horizon:], "target"] = np.nan

    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"time", "open", "high", "low", "close", "tick_volume", "real_volume", "spread", "target"}
    return [c for c in frame.columns if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])]
