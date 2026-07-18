from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.config import MT5Settings

log = logging.getLogger(__name__)

TIMEFRAME_MINUTES = {
    "M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5, "M6": 6,
    "M10": 10, "M12": 12, "M15": 15, "M20": 20, "M30": 30,
    "H1": 60, "H2": 120, "H4": 240, "D1": 1440,
}


class MarketConnector(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def shutdown(self) -> None: ...

    @abstractmethod
    def rates(self, symbol: str, timeframe: str, count: int, closed_only: bool = True) -> pd.DataFrame: ...

    @abstractmethod
    def symbol_info(self, symbol: str) -> dict[str, Any]: ...

    @abstractmethod
    def account_info(self) -> dict[str, Any]: ...

    @abstractmethod
    def open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def place_market_order(self, **kwargs: Any) -> dict[str, Any]: ...

    @abstractmethod
    def close_position(self, ticket: int, symbol: str, volume: float, side: str) -> dict[str, Any]: ...


class MT5Connector(MarketConnector):
    def __init__(self, settings: MT5Settings):
        self.settings = settings
        self.mt5 = None
        self._symbol_map: dict[str, str] = {}

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError("MetaTrader5 Python package is not installed or this is not Windows.") from exc
        self.mt5 = mt5

        kwargs: dict[str, Any] = {"timeout": self.settings.timeout_ms}
        if self.settings.login is not None:
            kwargs["login"] = int(self.settings.login)
        if self.settings.password:
            kwargs["password"] = self.settings.password
        if self.settings.server:
            kwargs["server"] = self.settings.server

        ok = (
            mt5.initialize(self.settings.terminal_path, **kwargs)
            if self.settings.terminal_path
            else mt5.initialize(**kwargs)
        )
        if not ok:
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        info = mt5.terminal_info()
        account = mt5.account_info()
        log.info("Connected to MT5 terminal=%s account=%s", getattr(info, "name", None), getattr(account, "login", None))

    def shutdown(self) -> None:
        if self.mt5 is not None:
            self.mt5.shutdown()

    def _resolve_symbol(self, requested: str) -> str:
        assert self.mt5 is not None
        if requested in self._symbol_map:
            return self._symbol_map[requested]
        if self.mt5.symbol_info(requested) is not None:
            self._symbol_map[requested] = requested
            return requested
        candidates = self.mt5.symbols_get(f"*{requested}*") or ()
        if not candidates:
            # Common broker suffix/prefix search fallback.
            all_symbols = self.mt5.symbols_get() or ()
            compact = requested.replace("/", "").upper()
            candidates = tuple(s for s in all_symbols if compact in s.name.replace("/", "").upper())
        if not candidates:
            raise RuntimeError(f"Broker has no symbol matching {requested}")
        def rank(item):
            name = item.name.upper()
            return (0 if name == requested.upper() else 1, len(name), name)
        resolved = sorted(candidates, key=rank)[0].name
        self._symbol_map[requested] = resolved
        log.info("Resolved configured symbol %s -> broker symbol %s", requested, resolved)
        return resolved

    def _tf(self, timeframe: str) -> int:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not connected")
        name = f"TIMEFRAME_{timeframe.upper()}"
        value = getattr(self.mt5, name, None)
        if value is None:
            raise ValueError(f"Unsupported MT5 timeframe: {timeframe}")
        return value

    def rates(self, symbol: str, timeframe: str, count: int, closed_only: bool = True) -> pd.DataFrame:
        assert self.mt5 is not None
        symbol = self._resolve_symbol(symbol)
        if not self.mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Cannot select symbol {symbol}: {self.mt5.last_error()}")
        start_pos = 1 if closed_only else 0
        rows = self.mt5.copy_rates_from_pos(symbol, self._tf(timeframe), start_pos, count)
        if rows is None or len(rows) == 0:
            raise RuntimeError(f"No rates for {symbol} {timeframe}: {self.mt5.last_error()}")
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        return df.sort_values("time").drop_duplicates("time").reset_index(drop=True)

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        assert self.mt5 is not None
        symbol = self._resolve_symbol(symbol)
        info = self.mt5.symbol_info(symbol)
        tick = self.mt5.symbol_info_tick(symbol)
        if info is None:
            raise RuntimeError(f"No symbol info for {symbol}")
        return {
            "point": float(info.point),
            "digits": int(info.digits),
            "volume_min": float(info.volume_min),
            "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step),
            "trade_tick_value": float(info.trade_tick_value or 0.0),
            "trade_tick_size": float(info.trade_tick_size or info.point),
            "bid": float(tick.bid if tick else 0.0),
            "ask": float(tick.ask if tick else 0.0),
            "spread_points": float((tick.ask - tick.bid) / info.point) if tick and info.point else math.inf,
        }

    def account_info(self) -> dict[str, Any]:
        assert self.mt5 is not None
        info = self.mt5.account_info()
        if info is None:
            raise RuntimeError(f"No account info: {self.mt5.last_error()}")
        return {
            "login": int(info.login),
            "balance": float(info.balance),
            "equity": float(info.equity),
            "margin_free": float(info.margin_free),
            "trade_allowed": bool(info.trade_allowed),
            "server": str(info.server),
        }

    def open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        assert self.mt5 is not None
        if symbol is not None:
            positions = self.mt5.positions_get(symbol=self._resolve_symbol(symbol))
        else:
            positions = self.mt5.positions_get()
        out = []
        for p in positions or ():
            out.append({
                "ticket": int(p.ticket),
                "symbol": str(p.symbol),
                "volume": float(p.volume),
                "side": "BUY" if p.type == self.mt5.POSITION_TYPE_BUY else "SELL",
                "profit": float(p.profit),
                "price_open": float(p.price_open),
            })
        return out

    def _filling_candidates(self, symbol: str) -> list[int]:
        """Order filling modes the broker allows for this symbol, most preferred first."""
        info = self.mt5.symbol_info(symbol)
        mask = int(getattr(info, "filling_mode", 0) or 0)
        candidates: list[int] = []
        if mask & 2:
            candidates.append(self.mt5.ORDER_FILLING_IOC)
        if mask & 1:
            candidates.append(self.mt5.ORDER_FILLING_FOK)
        candidates.append(self.mt5.ORDER_FILLING_RETURN)
        return candidates

    def place_market_order(self, **kwargs: Any) -> dict[str, Any]:
        assert self.mt5 is not None
        symbol = self._resolve_symbol(str(kwargs["symbol"]))
        side = str(kwargs["side"]).upper()
        volume = float(kwargs["volume"])
        sl = float(kwargs.get("sl") or 0.0)
        tp = float(kwargs.get("tp") or 0.0)
        deviation = int(kwargs.get("deviation", 20))
        magic = int(kwargs.get("magic", 260718))
        comment = str(kwargs.get("comment", "AETHER"))[:31]

        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"No tick for {symbol}")
        order_type = self.mt5.ORDER_TYPE_BUY if side == "BUY" else self.mt5.ORDER_TYPE_SELL
        price = tick.ask if side == "BUY" else tick.bid
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": deviation,
            "magic": magic,
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
        }

        last_result = None
        for filling in self._filling_candidates(symbol):
            request["type_filling"] = filling
            check = self.mt5.order_check(request)
            if check is None:
                raise RuntimeError(f"order_check failed: {self.mt5.last_error()}")
            if int(check.retcode) not in (0, self.mt5.TRADE_RETCODE_DONE):
                if int(check.retcode) == self.mt5.TRADE_RETCODE_INVALID_FILL:
                    continue
                raise RuntimeError(f"order_check rejected: retcode={check.retcode} {check.comment}")
            result = self.mt5.order_send(request)
            if result is None:
                raise RuntimeError(f"order_send failed: {self.mt5.last_error()}")
            last_result = result
            if int(result.retcode) == self.mt5.TRADE_RETCODE_INVALID_FILL:
                continue
            break
        if last_result is None:
            raise RuntimeError(f"No filling mode accepted by broker for {symbol}")
        if int(last_result.retcode) != self.mt5.TRADE_RETCODE_DONE:
            log.error("Order not filled %s %s: retcode=%s %s", symbol, side, last_result.retcode, last_result.comment)
        return last_result._asdict() if hasattr(last_result, "_asdict") else {"raw": str(last_result)}

    def close_position(self, ticket: int, symbol: str, volume: float, side: str) -> dict[str, Any]:
        assert self.mt5 is not None
        symbol = self._resolve_symbol(symbol)
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"No tick for {symbol}")
        closing_buy = side.upper() == "SELL"
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "position": int(ticket),
            "symbol": symbol,
            "volume": float(volume),
            "type": self.mt5.ORDER_TYPE_BUY if closing_buy else self.mt5.ORDER_TYPE_SELL,
            "price": tick.ask if closing_buy else tick.bid,
            "deviation": 20,
            "magic": 260718,
            "comment": "AETHER_CLOSE",
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        result = self.mt5.order_send(request)
        if result is None:
            raise RuntimeError(f"close order failed: {self.mt5.last_error()}")
        return result._asdict() if hasattr(result, "_asdict") else {"raw": str(result)}


class MockConnector(MarketConnector):
    """Deterministic synthetic market for installation tests and UI preview."""

    def __init__(self, seed: int = 20260718):
        self.seed = seed
        self.connected = False
        self._cache: dict[tuple[str, str], pd.DataFrame] = {}

    def connect(self) -> None:
        self.connected = True
        log.warning("Using MOCK market data. No real broker connection is active.")

    def shutdown(self) -> None:
        self.connected = False

    def _generate(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        key = (symbol, timeframe)
        needed = max(count + 50, 3000)
        cached = self._cache.get(key)
        if cached is not None and len(cached) >= needed:
            return cached.tail(count).copy()

        seed = self.seed + sum(map(ord, symbol + timeframe))
        rng = np.random.default_rng(seed)
        minutes = TIMEFRAME_MINUTES.get(timeframe, 1)
        end = pd.Timestamp.now(tz="UTC").floor(f"{minutes}min")
        times = pd.date_range(end=end, periods=needed, freq=f"{minutes}min", tz="UTC")

        base = 2000.0 if "XAU" in symbol else (60000.0 if "BTC" in symbol else 1.1)
        scale = base * (0.00045 if base < 10 else 0.0012)
        regime = np.sin(np.arange(needed) / 90.0) * scale * 0.08
        innovations = rng.normal(regime, scale, needed)
        close = base + np.cumsum(innovations)
        open_ = np.r_[close[0], close[:-1]]
        wick = np.abs(rng.normal(scale * 0.55, scale * 0.25, needed))
        high = np.maximum(open_, close) + wick
        low = np.minimum(open_, close) - wick
        vol = rng.lognormal(mean=7.0, sigma=0.45, size=needed).astype(int)
        spread = np.maximum(1, rng.normal(15, 4, needed)).astype(int)
        df = pd.DataFrame({
            "time": times,
            "open": open_, "high": high, "low": low, "close": close,
            "tick_volume": vol, "spread": spread, "real_volume": 0,
        })
        self._cache[key] = df
        return df.tail(count).reset_index(drop=True)

    def rates(self, symbol: str, timeframe: str, count: int, closed_only: bool = True) -> pd.DataFrame:
        if not self.connected:
            raise RuntimeError("Mock connector is not connected")
        return self._generate(symbol, timeframe, count)

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        point = 0.01 if "XAU" in symbol else (0.1 if "BTC" in symbol else 0.00001)
        price = float(self._generate(symbol, "M1", 1)["close"].iloc[-1])
        return {
            "point": point, "digits": 2 if point >= 0.01 else 5,
            "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
            "trade_tick_value": 1.0, "trade_tick_size": point,
            "bid": price - point * 7, "ask": price + point * 7, "spread_points": 14.0,
        }

    def account_info(self) -> dict[str, Any]:
        return {"login": 0, "balance": 10_000.0, "equity": 10_000.0, "margin_free": 10_000.0,
                "trade_allowed": False, "server": "MOCK"}

    def open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    def place_market_order(self, **kwargs: Any) -> dict[str, Any]:
        return {"retcode": 0, "order": 0, "deal": 0, "comment": "MOCK_ONLY", **kwargs}

    def close_position(self, ticket: int, symbol: str, volume: float, side: str) -> dict[str, Any]:
        return {"retcode": 0, "position": ticket, "symbol": symbol, "volume": volume, "side": side}
