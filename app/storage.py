from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.types import ModelMetrics, Signal


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def init_schema(self) -> None:
        with self.conn() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                bar_time TEXT NOT NULL,
                direction TEXT NOT NULL,
                confidence REAL NOT NULL,
                p_down REAL NOT NULL,
                p_flat REAL NOT NULL,
                p_up REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL,
                take_profit REAL,
                threshold_used REAL NOT NULL,
                model_version TEXT NOT NULL,
                reasons_json TEXT NOT NULL,
                agents_json TEXT NOT NULL,
                execution_mode TEXT NOT NULL,
                execution_json TEXT,
                outcome TEXT,
                outcome_return REAL,
                graded_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(symbol, timeframe, bar_time)
            );
            CREATE INDEX IF NOT EXISTS idx_signals_created ON signals(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_signals_symbol_tf ON signals(symbol, timeframe, bar_time DESC);
            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                samples INTEGER NOT NULL,
                balanced_accuracy REAL NOT NULL,
                log_loss REAL NOT NULL,
                up_precision REAL NOT NULL,
                down_precision REAL NOT NULL,
                trained_at TEXT NOT NULL,
                version TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS engine_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS component_reliability (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                component TEXT NOT NULL,
                kind TEXT NOT NULL,
                ewma REAL NOT NULL,
                samples INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(symbol, timeframe, component)
            );
            """)

    def save_signal(self, signal: Signal, mode: str, execution: dict[str, Any] | None = None) -> int | None:
        with self.conn() as db:
            cur = db.execute("""
                INSERT OR IGNORE INTO signals (
                    symbol,timeframe,bar_time,direction,confidence,p_down,p_flat,p_up,
                    entry_price,stop_loss,take_profit,threshold_used,model_version,
                    reasons_json,agents_json,execution_mode,execution_json,created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                signal.symbol, signal.timeframe, signal.bar_time.isoformat(), signal.direction.value,
                signal.confidence, signal.p_down, signal.p_flat, signal.p_up, signal.entry_price,
                signal.stop_loss, signal.take_profit, signal.threshold_used, signal.model_version,
                json.dumps(signal.reasons), json.dumps(signal.agent_payload), mode,
                json.dumps(execution) if execution else None, signal.created_at.isoformat(),
            ))
            return int(cur.lastrowid) if cur.rowcount else None

    def save_metrics(self, metrics: ModelMetrics) -> None:
        with self.conn() as db:
            db.execute("""
                INSERT OR REPLACE INTO model_metrics
                (symbol,timeframe,samples,balanced_accuracy,log_loss,up_precision,down_precision,trained_at,version)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (
                metrics.symbol, metrics.timeframe, metrics.samples, metrics.balanced_accuracy,
                metrics.log_loss, metrics.up_precision, metrics.down_precision,
                metrics.trained_at.isoformat(), metrics.version,
            ))

    def recent_signals(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.conn() as db:
            rows = db.execute("SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def signals_since(self, iso_time: str) -> list[dict[str, Any]]:
        with self.conn() as db:
            rows = db.execute("SELECT * FROM signals WHERE created_at >= ? ORDER BY id DESC", (iso_time,)).fetchall()
        return [dict(r) for r in rows]

    def last_signal(self, symbol: str, timeframe: str) -> dict[str, Any] | None:
        with self.conn() as db:
            row = db.execute(
                "SELECT * FROM signals WHERE symbol=? AND timeframe=? ORDER BY bar_time DESC LIMIT 1",
                (symbol, timeframe),
            ).fetchone()
        return dict(row) if row else None

    def ungraded_signals(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.conn() as db:
            rows = db.execute(
                "SELECT * FROM signals WHERE outcome IS NULL ORDER BY id ASC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def grade_signal(self, signal_id: int, outcome: str, outcome_return: float) -> None:
        with self.conn() as db:
            db.execute(
                "UPDATE signals SET outcome=?, outcome_return=?, graded_at=? WHERE id=?",
                (outcome, outcome_return, datetime.now(timezone.utc).isoformat(), signal_id),
            )

    def reliability(self, symbol: str, timeframe: str) -> dict[str, dict[str, Any]]:
        with self.conn() as db:
            rows = db.execute(
                "SELECT component, kind, ewma, samples FROM component_reliability WHERE symbol=? AND timeframe=?",
                (symbol, timeframe),
            ).fetchall()
        return {r["component"]: {"kind": r["kind"], "ewma": float(r["ewma"]), "samples": int(r["samples"])} for r in rows}

    def all_reliability(self) -> list[dict[str, Any]]:
        with self.conn() as db:
            rows = db.execute(
                "SELECT symbol, timeframe, component, kind, ewma, samples, updated_at "
                "FROM component_reliability ORDER BY symbol, timeframe, kind, component"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_reliability(self, symbol: str, timeframe: str, hits: dict[str, tuple[str, bool]], alpha: float) -> None:
        """EWMA-update each component's live accuracy from one graded outcome."""
        now = datetime.now(timezone.utc).isoformat()
        with self.conn() as db:
            for component, (kind, hit) in hits.items():
                row = db.execute(
                    "SELECT ewma, samples FROM component_reliability WHERE symbol=? AND timeframe=? AND component=?",
                    (symbol, timeframe, component),
                ).fetchone()
                target = 1.0 if hit else 0.0
                if row:
                    ewma = float(row["ewma"]) + alpha * (target - float(row["ewma"]))
                    samples = int(row["samples"]) + 1
                else:
                    ewma, samples = 0.5 + alpha * (target - 0.5), 1
                db.execute("""
                    INSERT INTO component_reliability(symbol,timeframe,component,kind,ewma,samples,updated_at)
                    VALUES(?,?,?,?,?,?,?)
                    ON CONFLICT(symbol,timeframe,component) DO UPDATE SET
                        ewma=excluded.ewma, samples=excluded.samples, kind=excluded.kind, updated_at=excluded.updated_at
                """, (symbol, timeframe, component, kind, ewma, samples, now))

    def performance(self, limit: int = 1000) -> dict[str, Any]:
        with self.conn() as db:
            rows = db.execute(
                "SELECT direction,outcome,outcome_return,confidence FROM signals "
                "WHERE outcome IN ('WIN','LOSS','FLAT') ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        if not rows:
            return {"graded": 0, "wins": 0, "losses": 0, "flats": 0, "win_rate": None, "avg_return": None}
        data = [dict(r) for r in rows]
        wins = sum(r["outcome"] == "WIN" for r in data)
        losses = sum(r["outcome"] == "LOSS" for r in data)
        flats = sum(r["outcome"] == "FLAT" for r in data)
        decisive = wins + losses
        return {
            "graded": len(data), "wins": wins, "losses": losses, "flats": flats,
            "win_rate": wins / decisive if decisive else None,
            "avg_return": sum(float(r["outcome_return"] or 0) for r in data) / len(data),
        }

    def set_state(self, key: str, value: Any) -> None:
        with self.conn() as db:
            db.execute("""
                INSERT INTO engine_state(key,value_json,updated_at) VALUES(?,?,?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
            """, (key, json.dumps(value), datetime.now(timezone.utc).isoformat()))

    def get_state(self, key: str, default: Any = None) -> Any:
        with self.conn() as db:
            row = db.execute("SELECT value_json FROM engine_state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default
