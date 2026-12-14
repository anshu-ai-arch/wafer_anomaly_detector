import numpy as np
from specagent.data.splits import cap_per_class, group_split, stratified_split
from specagent.data.wm811k import render
from specagent.eval import baselines


def test_splits():
    y = np.array(["a"] * 100 + ["b"] * 50 + ["c"] * 5)
    s = stratified_split(y, seed=0)
    assert (s[y == "c"] == "rare").all()
    assert (s[y == "a"] == "ref").sum() == 50 and (s[y == "a"] == "test").sum() == 30
    assert (stratified_split(y, seed=0) == s).all()
    g = np.repeat(np.arange(200), 5)
    gs = group_split(g)
    assert all(len(set(gs[g == i])) == 1 for i in range(200))
    capped = cap_per_class(np.array(["a"] * 1000), gs, {"ref": 10, "calib": 5, "test": 7})
    assert (capped == "ref").sum() == 10 and (capped == "test").sum() == 7


def test_baselines_separable():
    rng = np.random.default_rng(0)
    cents = rng.normal(size=(4, 32))
    y = np.repeat(np.array(list("abcd")), 60)
    X = cents[np.repeat(np.arange(4), 60)] + 0.3 * rng.normal(size=(240, 32))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    tr, te = np.arange(240) % 2 == 0, np.arange(240) % 2 == 1
    classes = list("abcd")
    res = baselines.full_pool(X[tr], y[tr], X[te], y[te], X[te], y[te], classes)
    assert res["linear"]["macro_f1"] > 0.95 and res["knn_k5"]["macro_f1"] > 0.95
    curve = baselines.kshot_curve(X[tr], y[tr], X[te], y[te], classes, shots=(1, 5), seeds=2)
    assert curve["5"]["linear"]["macro_f1_mean"] > 0.9


def test_render():
    im = render(np.array([[0, 1], [2, 1]]), size=8)
    assert im.size == (8, 8) and im.getpixel((7, 0)) == (70, 130, 180) and im.getpixel((0, 7)) == (255, 220, 0)


def test_confidence_tools():
    import numpy as np
    from specagent.eval import confidence as cf
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    logits = rng.normal(0, 1, (600, 3)); logits[np.arange(600), y] += 1.5
    P = np.exp(logits * 4); P /= P.sum(1, keepdims=True)          # over-confident on purpose
    T = cf.fit_temperature(P[:300], y[:300])
    assert T > 1.5
    before, after = cf.summary(P[300:], y[300:]), cf.summary(cf.scale(P[300:], T), y[300:])
    assert after["ece"] < before["ece"] and after["accuracy"] == before["accuracy"]
    cov, acc = cf.risk_coverage(P.max(1), P.argmax(1) == y)
    assert acc[:60].mean() > acc[-1]
    H = cf.hybrid(P, P, 0.5)
    assert (H.argmax(1) == P.argmax(1)).all()
