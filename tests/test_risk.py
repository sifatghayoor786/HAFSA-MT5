from app.config import RiskSettings
from app.risk import RiskManager
from app.types import Direction


def test_risk_plan_has_directional_sl_tp():
    manager = RiskManager(RiskSettings())
    info = {"volume_min": 0.01, "volume_max": 10, "volume_step": 0.01,
            "trade_tick_value": 1, "trade_tick_size": 0.00001, "digits": 5}
    account = {"balance": 10000}
    buy = manager.plan(Direction.UP, 1.1, 0.001, account, info)
    sell = manager.plan(Direction.DOWN, 1.1, 0.001, account, info)
    assert buy.allowed and buy.stop_loss < 1.1 < buy.take_profit
    assert sell.allowed and sell.take_profit < 1.1 < sell.stop_loss
