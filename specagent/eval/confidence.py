"""Confidence analysis on saved class probabilities (no GPU needed).

  temperature scaling  - one number T fitted on the calib split so that stated
                         confidence matches accuracy
  risk-coverage        - if only the most confident x% are auto-labeled and the
                         rest go to a human, how accurate are the auto labels
  hybrid               - weighted product of two probability sources"""
import numpy as np

from .metrics import ece

EPS = 1e-6


def scale(P, T):
    L = np.log(np.asarray(P, float) + EPS) / T
    L -= L.max(1, keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(1, keepdims=True)


def fit_temperature(P, y_idx, grid=np.geomspace(0.05, 20, 120)):
    nll = [-np.log(scale(P, T)[np.arange(len(y_idx)), y_idx] + EPS).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def risk_coverage(conf, correct):
    """coverage (fraction auto-labeled, most confident first) and accuracy on that part."""
    order = np.argsort(-np.asarray(conf))
    c = np.asarray(correct, float)[order]
    n = np.arange(1, len(c) + 1)
    return n / len(c), np.cumsum(c) / n


def coverage_at_accuracy(conf, correct, target):
    """Largest fraction that can be auto-labeled while keeping accuracy >= target."""
    cov, acc = risk_coverage(conf, correct)
    ok = np.flatnonzero(acc >= target)
    return float(cov[ok[-1]]) if len(ok) else 0.0


def threshold_for_accuracy(conf, correct, target):
    """Confidence threshold (chosen on calib) above which accuracy >= target; None if unreachable."""
    order = np.argsort(-np.asarray(conf))
    c = np.asarray(correct, float)[order]
    acc = np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.flatnonzero(acc >= target)
    return float(np.asarray(conf)[order][ok[-1]]) if len(ok) else None


def hybrid(Pa, Pb, w):
    L = w * np.log(np.asarray(Pa) + EPS) + (1 - w) * np.log(np.asarray(Pb) + EPS)
    L -= L.max(1, keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(1, keepdims=True)


def summary(P, y_idx):
    pred, conf = P.argmax(1), P.max(1)
    ok = pred == y_idx
    return {"accuracy": float(ok.mean()), "ece": ece(conf, ok), "mean_confidence": float(conf.mean()),
            "coverage_at_90": coverage_at_accuracy(conf, ok, 0.90), "coverage_at_95": coverage_at_accuracy(conf, ok, 0.95)}
