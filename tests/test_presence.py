import numpy as np
import pytest

from specagent.presence import PresenceGate


def test_presence_separates_clean_from_defect_and_checks_fit():
    rng = np.random.default_rng(12)
    y = np.tile([0, 1], 100)
    X = (y * 6 - 3)[:, None] + rng.normal(0, .2, (200, 3))
    gate = PresenceGate().fit(X[:100], y[:100], X[100:150], y[100:150])
    assert np.array_equal(gate.predict(X[150:]), y[150:].astype(bool))
    assert "does not validate" in gate.to_dict()["scope"]
    with pytest.raises(ValueError):
        PresenceGate().predict(X)
    with pytest.raises(ValueError):
        PresenceGate().fit(X, np.ones(200), X, y)
