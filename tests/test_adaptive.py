import json

from app.adaptive import ReliabilityTracker
from app.storage import Storage
from app.types import Direction


def make_storage(tmp_path):
    return Storage(tmp_path / "test.db")


def payload(agent_up=True, model_up=True):
    agent = {"p_down": 0.1, "p_flat": 0.2, "p_up": 0.7} if agent_up else {"p_down": 0.7, "p_flat": 0.2, "p_up": 0.1}
    probs = [0.1, 0.2, 0.7] if model_up else [0.7, 0.2, 0.1]
    return json.dumps({
        "momentum_flow": agent,
        "models": {"hgb": probs},
        "blend": {"agreement": 1.0},
    })


def test_reliability_learns_from_grades(tmp_path):
    storage = make_storage(tmp_path)
    tracker = ReliabilityTracker(storage, alpha=0.2)
    record = {"symbol": "EURUSD", "timeframe": "M1", "agents_json": payload(agent_up=True, model_up=True)}

    tracker.update_from_grade(record, Direction.UP)   # both correct
    weights = tracker.weights("EURUSD", "M1")
    assert weights["momentum_flow"] > 0.5
    assert weights["model:hgb"] > 0.5

    for _ in range(10):
        tracker.update_from_grade(record, Direction.DOWN)  # both keep being wrong
    weights = tracker.weights("EURUSD", "M1")
    assert weights["momentum_flow"] < 0.5
    assert weights["model:hgb"] < 0.5


def test_flat_outcomes_do_not_update(tmp_path):
    storage = make_storage(tmp_path)
    tracker = ReliabilityTracker(storage)
    record = {"symbol": "EURUSD", "timeframe": "M1", "agents_json": payload()}
    tracker.update_from_grade(record, Direction.FLAT)
    assert tracker.weights("EURUSD", "M1") == {}


def test_shrinkage_keeps_small_samples_near_prior():
    one_hit = ReliabilityTracker.shrunk(1.0, 1)
    many_hits = ReliabilityTracker.shrunk(1.0, 200)
    assert one_hit < 0.56
    assert many_hits > 0.9
