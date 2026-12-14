import numpy as np

from specagent.calibrate import Calibrator, option_order


def test_option_order_is_reproducible_and_a_permutation():
    ranked = ["a", "b", "c", "d"]
    o1, o2 = option_order("img7", ranked), option_order("img7", ranked)
    assert o1 == o2 and sorted(o1) == ranked


def test_debias_removes_letter_preference():
    rng = np.random.default_rng(0)
    classes = ["a", "b", "c"]
    n = 3000
    y = rng.integers(0, 3, n)
    orders = [list(rng.permutation(classes)) for _ in range(n)]
    bias = np.array([2.0, 1.0, 1.0])            # model over-picks the first letter
    P = np.zeros((n, 3))
    for i in range(n):
        for pos, c in enumerate(orders[i]):
            P[i, classes.index(c)] = (3.0 if classes.index(c) == y[i] else 1.0) * bias[pos]
    P /= P.sum(1, keepdims=True)
    cal = Calibrator().fit(P, y, orders, classes)
    assert cal.letter_prior[0] > cal.letter_prior[1]
    Q = cal.debias(P, orders, classes)
    first = np.array([Q[i, classes.index(o[0])] for i, o in enumerate(orders)]).mean()
    assert abs(first - 1 / 3) < 0.03


def test_roundtrip_and_temperature_lowers_overconfidence(tmp_path):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    correct = rng.random(2000) < 0.7            # 70 % accurate ...
    pred = np.where(correct, y, 1 - y)
    P = np.where(np.eye(2)[pred] == 1, 0.99, 0.01)  # ... but claims 99 %
    cal = Calibrator().fit(P, y)
    assert cal.temperature > 1
    assert abs(cal.transform(P).max(1).mean() - 0.7) < 0.05
    cal.save(tmp_path / "c.json")
    assert Calibrator.load(tmp_path / "c.json").temperature == round(cal.temperature, 5)
