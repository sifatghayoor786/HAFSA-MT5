from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from app.config import load_settings
from app.connectors import MT5Connector, MockConnector
from app.dashboard import create_app
from app.engine import AetherEngine


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def make_connector(settings, force_mock: bool = False):
    if force_mock:
        return MockConnector()
    connector = MT5Connector(settings.mt5)
    try:
        connector.connect()
        connector.shutdown()
        return connector
    except Exception as exc:
        if settings.engine.mock_when_mt5_unavailable and settings.engine.mode in {"paper", "signal_only"}:
            logging.getLogger(__name__).warning("MT5 unavailable (%s); falling back to mock data.", exc)
            return MockConnector()
        raise


def cmd_run(args) -> int:
    settings = load_settings(args.config)
    setup_logging(settings.log_level)
    connector = make_connector(settings, args.mock)
    engine = AetherEngine(settings, connector)
    engine.connect()
    if args.once:
        signals = engine.scan_once()
        print(f"Scan complete. Signals created: {len(signals)}")
        engine.shutdown()
        return 0
    engine.run_forever()
    return 0


def cmd_dashboard(args) -> int:
    settings = load_settings(args.config)
    setup_logging(settings.log_level)
    app = create_app(settings.database_path)
    uvicorn.run(app, host=settings.dashboard.host, port=settings.dashboard.port, log_level=settings.log_level.lower())
    return 0


def cmd_doctor(args) -> int:
    settings = load_settings(args.config)
    setup_logging(settings.log_level)
    print("AETHER doctor")
    print(f"Config: {Path(args.config).resolve()}")
    print(f"Mode: {settings.engine.mode}")
    print(f"Symbols: {len(settings.engine.symbols)}")
    print(f"Timeframes: {settings.engine.timeframes}")
    try:
        connector = MT5Connector(settings.mt5)
        connector.connect()
        print("MT5 connection: OK")
        print("Account:", connector.account_info())
        sample = connector.rates(settings.engine.symbols[0], settings.engine.timeframes[0], 10)
        print(f"Data test: OK ({len(sample)} bars)")
        connector.shutdown()
    except Exception as exc:
        print(f"MT5 connection: FAILED — {exc}")
        print("Mock self-test will run instead.")
        mock = MockConnector(); mock.connect()
        sample = mock.rates(settings.engine.symbols[0], settings.engine.timeframes[0], 10)
        print(f"Mock data test: OK ({len(sample)} bars)")
        mock.shutdown()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AETHER MT5 adaptive market-intelligence engine")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the market scanner")
    run.add_argument("--once", action="store_true", help="Perform one scan and exit")
    run.add_argument("--mock", action="store_true", help="Use synthetic data; never connects to broker")
    run.set_defaults(func=cmd_run)

    dash = sub.add_parser("dashboard", help="Start local dashboard")
    dash.set_defaults(func=cmd_dashboard)

    doctor = sub.add_parser("doctor", help="Test installation, MT5 and market data")
    doctor.set_defaults(func=cmd_doctor)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
