from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(slots=True)
class MT5Settings:
    terminal_path: str | None = None
    login: int | None = None
    password: str | None = None
    server: str | None = None
    timeout_ms: int = 60_000


@dataclass(slots=True)
class EngineSettings:
    mode: str = "paper"  # signal_only | paper | demo | live
    poll_seconds: float = 5.0
    history_bars: int = 2500
    min_train_bars: int = 900
    retrain_every_bars: int = 250
    prediction_horizon_bars: int = 1
    symbols: list[str] = field(default_factory=lambda: [
        "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NZDUSD",
        "EURJPY", "GBPJPY", "XAUUSD", "BTCUSD"
    ])
    timeframes: list[str] = field(default_factory=lambda: ["M1", "M5"])
    closed_bars_only: bool = True
    mock_when_mt5_unavailable: bool = True


@dataclass(slots=True)
class SignalSettings:
    min_confidence: float = 0.62
    hard_confidence_floor: float = 0.56
    neutral_probability: float = 0.46
    target_signals_per_hour: float = 2.5
    max_signals_per_hour: int = 8
    cooldown_bars: int = 2
    max_spread_points: dict[str, float] = field(default_factory=lambda: {
        "default": 35.0,
        "XAUUSD": 80.0,
        "BTCUSD": 2000.0,
    })


@dataclass(slots=True)
class RiskSettings:
    risk_per_trade_pct: float = 0.25
    max_daily_loss_pct: float = 1.5
    max_open_positions: int = 3
    max_positions_per_symbol: int = 1
    atr_stop_multiple: float = 1.2
    reward_risk_ratio: float = 1.3
    fixed_lot_fallback: float = 0.01
    hold_bars: int = 1
    allow_weekend_crypto: bool = True


@dataclass(slots=True)
class DashboardSettings:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass(slots=True)
class Settings:
    project_root: Path
    mt5: MT5Settings
    engine: EngineSettings
    signal: SignalSettings
    risk: RiskSettings
    dashboard: DashboardSettings
    database_path: Path
    model_dir: Path
    log_level: str = "INFO"


def _merge_dataclass(cls: type, values: dict[str, Any] | None):
    return cls(**(values or {}))


def load_settings(config_path: str | Path = "config.yaml") -> Settings:
    load_dotenv()
    path = Path(config_path).resolve()
    root = path.parent
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. Copy config.example.yaml to config.yaml."
        )

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mt5_raw = raw.get("mt5", {})

    login_env = os.getenv("MT5_LOGIN")
    mt5 = MT5Settings(
        terminal_path=os.getenv("MT5_TERMINAL_PATH") or mt5_raw.get("terminal_path"),
        login=int(login_env) if login_env else mt5_raw.get("login"),
        password=os.getenv("MT5_PASSWORD") or mt5_raw.get("password"),
        server=os.getenv("MT5_SERVER") or mt5_raw.get("server"),
        timeout_ms=int(mt5_raw.get("timeout_ms", 60_000)),
    )

    engine = _merge_dataclass(EngineSettings, raw.get("engine"))
    signal = _merge_dataclass(SignalSettings, raw.get("signal"))
    risk = _merge_dataclass(RiskSettings, raw.get("risk"))
    dashboard = _merge_dataclass(DashboardSettings, raw.get("dashboard"))

    mode_override = os.getenv("AETHER_MODE")
    if mode_override:
        engine.mode = mode_override.lower().strip()

    database_path = root / raw.get("database_path", "data/aether.db")
    model_dir = root / raw.get("model_dir", "data/models")
    database_path.parent.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        project_root=root,
        mt5=mt5,
        engine=engine,
        signal=signal,
        risk=risk,
        dashboard=dashboard,
        database_path=database_path,
        model_dir=model_dir,
        log_level=str(raw.get("log_level", "INFO")).upper(),
    )
