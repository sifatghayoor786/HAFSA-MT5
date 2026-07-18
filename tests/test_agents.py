from app.agents import AgentCouncil
from app.features import build_features
from tests.test_features import sample


def test_agent_probabilities_normalize():
    frame = build_features(sample(500))
    opinions = AgentCouncil().analyze(frame)
    assert len(opinions) >= 5
    for op in opinions:
        assert abs(op.p_down + op.p_flat + op.p_up - 1.0) < 1e-8
        assert 0 <= op.confidence <= 1
