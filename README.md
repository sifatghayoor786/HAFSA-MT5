# AETHER MT5 — Adaptive Market Intelligence Engine

AETHER is a runnable Windows/Python project for MetaTrader 5. It does **not** rely on one fixed entry strategy. Instead, every newly closed candle is evaluated by a council of independent evidence agents plus three machine-learning models. Their probabilities are blended, disagreement is penalized, and every emitted prediction is stored and graded.

## How the system avoids fixed logic (v1.1)

Three mechanisms make decisions come from live, observed knowledge rather than hardcoded rules:

1. **Learned component reliability.** Every agent and every ML model has a per-symbol/per-timeframe reliability score stored in SQLite. Each time a signal is graded against the real next candle, every component that voted on that signal is scored: right votes raise its reliability, wrong votes lower it (exponentially weighted, shrunk toward a neutral 0.5 prior until enough live evidence exists). Ensemble weights are computed from these live scores on every decision — an agent that keeps being wrong on GBPJPY M1 automatically loses influence on GBPJPY M1, while staying influential wherever it is actually accurate.
2. **Cross-market currency strength.** The scanner does not judge each pair in isolation. Every scan cycle pools volatility-normalized momentum from all scanned markets into live strength readings for USD, EUR, GBP, JPY, AUD, NZD, CAD, XAU and BTC. A dedicated `cross_market_flow` agent then judges each pair by its two currencies' live strength differential — so a EURUSD decision knows what EUR and USD are doing across the whole scanned market right now. Its influence is also reliability-learned, never fixed.
3. **Continuous retraining.** The ML models retrain from the broker's own recent candles as new bars accumulate, with a chronological train/validation split. Model files carry no market assumptions; delete them and they rebuild from current broker data.

## What is included

- MT5 candle connector with automatic broker-symbol suffix matching (`EURUSD`, `EURUSDm`, etc.)
- Parallel configuration for FX, gold and crypto symbols across multiple timeframes
- Candle anatomy, wick/body pressure, engulfing, inside/outside-bar and rejection analysis
- Market structure, trend efficiency, breakout context and range-position analysis
- Momentum, acceleration, tick-volume and volatility-regime analysis
- Historical nearest-pattern memory
- Live cross-market currency-strength agent fed by all scanned pairs
- Histogram Gradient Boosting, Random Forest and Logistic Regression probability models
- Chronological validation split to reduce future-data leakage
- Live-outcome reliability learning: agent/model weights earned per market from graded results
- Disagreement penalty across all evidence sources
- Adaptive frequency controller with a hard confidence floor
- Paper, demo and guarded live modes
- ATR-based stop, target and account-risk position sizing
- Enforced position limits (total and per-symbol) and a daily-loss circuit breaker
- Broker filling-mode auto-detection (FOK/IOC/RETURN) with retry on rejection
- SQLite auditable signal/outcome ledger and automatic next-candle grading
- Local FastAPI dashboard
- Mock-data mode for installation testing without MT5
- Automated unit tests

## Important reality

This is an adaptive probabilistic engine, not a guaranteed predictor. “All trading knowledge” cannot literally be embedded as certainty. The system operationalizes multiple schools of price-action evidence and learns from the connected broker’s historical candles. More symbols and lower timeframes can increase opportunity frequency, but the software will not manufacture a trade solely to meet a quota.

## Windows installation

Use **64-bit Python 3.11** and the desktop MetaTrader 5 terminal.

1. Extract the folder.
2. Open MetaTrader 5 and log in to an **MT5 demo account**.
3. Double-click `install_windows.bat`.
4. Open `.env` in Notepad and add the terminal path, login, password and exact server name.
5. Double-click `doctor.bat`.
6. Start the engine with `start_engine.bat`.
7. In a second window, run `start_dashboard.bat`.
8. Open `http://127.0.0.1:8000`.

Example `.env`:

```dotenv
MT5_TERMINAL_PATH=C:/Program Files/MetaTrader 5/terminal64.exe
MT5_LOGIN=12345678
MT5_PASSWORD=your_demo_password
MT5_SERVER=YourBroker-Demo
AETHER_MODE=paper
ALLOW_LIVE_TRADING=NO
```

Do not share `.env`; it contains credentials.

## First safe run

Keep this in `config.yaml`:

```yaml
engine:
  mode: paper
```

Then run:

```powershell
.\.venv\Scripts\activate
python -m app --config config.yaml doctor
python -m app --config config.yaml run --once
python -m app --config config.yaml run
```

The first scan trains a separate ensemble for each symbol/timeframe. For a faster first test, temporarily use:

```yaml
engine:
  symbols: [EURUSD, XAUUSD]
  timeframes: [M1]
```

After it runs correctly, expand the market list.

## Modes

| Mode | Behaviour |
|---|---|
| `signal_only` | Creates signals and ledger records; no simulated order |
| `paper` | Records a hypothetical order with volume, SL and TP |
| `demo` | Sends orders to the connected account; use only on an MT5 demo account initially |
| `live` | Sends orders to the connected account and requires a second environment lock |

Live mode requires both:

```dotenv
AETHER_MODE=live
ALLOW_LIVE_TRADING=I_UNDERSTAND_THE_RISK
```

Changing these values does not make a model reliable. Validate the exact broker, symbols, spread, slippage and execution behaviour on demo first.

## Signal frequency

The default scanner covers 10 markets on M1 and M5. `target_signals_per_hour` guides a small threshold adjustment, but `hard_confidence_floor` prevents the controller from lowering quality indefinitely.

Relevant settings:

```yaml
signal:
  min_confidence: 0.62
  hard_confidence_floor: 0.56
  target_signals_per_hour: 2.5
  max_signals_per_hour: 8
  cooldown_bars: 2
```

Do not lower the hard floor merely to obtain more trades. A better frequency expansion is adding liquid symbols or another validated timeframe.

## Model validation

Each model is trained chronologically: the earlier 80% is used for training and the later 20% for validation. The dashboard’s observed win rate comes only from graded signals in the SQLite ledger. It is not a backfilled or hardcoded claim.

Model files are stored in `data/models/`. Delete a symbol’s `.joblib` file to force retraining from scratch.

## Broker symbol names

The connector tries to resolve suffixes automatically. For example, configured `XAUUSD` may resolve to `XAUUSDm`. Check the terminal log to confirm the match. If it chooses an unwanted contract, place the broker’s exact symbol name directly in `config.yaml`.

## Dashboard API

- `/` — dashboard (signals, live currency strength, learned component reliabilities)
- `/api/status` — connection, engine, performance and live market-context state
- `/api/signals?limit=100` — latest ledger entries
- `/api/performance` — graded results summary
- `/api/reliability` — per-market learned reliability of every agent and model

## Tests

```powershell
pip install pytest
pytest -q
```

## Operational cautions

- Keep MT5 open and logged in while using the real connector.
- In MT5, increase **Max bars in chart** if the terminal returns insufficient history.
- Different brokers have different symbol names, spreads, tick values, stop levels and filling policies.
- Weekend FX markets are closed; crypto availability depends on the broker.
- News shocks and regime changes can invalidate historical relationships.
- Use a VPS only after local demo operation is stable.
