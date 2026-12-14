import numpy as np
from PIL import Image

from specagent import agent
from specagent.conformal import ConformalSets, ShortlistCorrector, set_report


def _toy(n, C=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n)
    logits = rng.normal(0, 1, (n, C))
    logits[np.arange(n), y] += 1.5
    P = np.exp(logits); P /= P.sum(1, keepdims=True)
    return P, y


def test_conformal_reaches_target_coverage():
    Pc, yc = _toy(2000, seed=1)
    Pt, yt = _toy(4000, seed=2)
    for mondrian in (False, True):
        S = ConformalSets(0.1, mondrian).fit(Pc, yc).predict(Pt)
        rep = set_report(S, yt, list("abcde"))
        assert rep["coverage"] >= 0.88
        assert S.sum(1).min() >= 1


def test_small_calibration_retains_all_classes_and_uses_exact_rank():
    # One very confident observation cannot establish 90% coverage.
    cal = ConformalSets(alpha=0.1).fit(np.array([[0.99, 0.01]]), np.array([0]))
    assert cal.predict(np.array([[0.6, 0.4]])).all()
    assert ConformalSets._q(np.array([0.1, 0.2, 0.3, 0.4]), 0.4) == 0.3
    assert ConformalSets._q(np.array([]), 0.1) == 1.0


def test_shortlist_corrector_moves_mass_outside_when_shortlist_misses():
    rng = np.random.default_rng(3)
    n, C = 3000, 6
    P_dino = rng.dirichlet(np.ones(C), n)
    y = np.array([rng.choice(C, p=p) for p in P_dino])
    mask = (np.argsort(-P_dino, 1)[:, :2][:, :, None] == np.arange(C)).any(1).astype(float)
    P_vlm = mask * rng.random((n, C)) + 1e-9
    P_vlm[np.arange(n), y] += 2 * mask[np.arange(n), y]       # VLM is right only when shown the class
    P_vlm /= P_vlm.sum(1, keepdims=True)
    P = ShortlistCorrector().fit(P_vlm, P_dino, mask, y).transform(P_vlm, P_dino, mask)
    assert np.allclose(P.sum(1), 1)
    outside_mass = (P * (1 - mask)).sum(1).mean()
    true_miss = 1 - mask[np.arange(n), y].mean()
    assert abs(outside_mass - true_miss) < 0.08


def test_none_option_is_added_as_last_letter():
    pack = {"image_legend": "legend", "cards": [{"class": "x", "summary": "s", "criteria": ["c"]},
                                                 {"class": "y", "summary": "s", "criteria": ["c"]}]}
    img = Image.new("RGB", (8, 8))
    text = " ".join(p for p in agent.decide_parts(img, ["x", "y"], pack, none_option=True) if isinstance(p, str))
    assert "C. " + agent.NONE_OPTION in text
    text = " ".join(p for p in agent.decide_parts(img, ["x", "y"], pack) if isinstance(p, str))
    assert agent.NONE_OPTION not in text
