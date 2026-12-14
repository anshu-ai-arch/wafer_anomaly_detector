"""Part 3: account for shortlist misses, and give prediction sets with a coverage guarantee.

ShortlistCorrector
    The VLM only sees the top-k classes from DINOv2, so its probabilities are
    conditional on "the true class is in the shortlist". We estimate
    r = P(true class in shortlist | evidence) with a small logistic model fitted
    on calib, and combine:
        P(c) = r * P_vlm(c)                          for c in the shortlist
        P(c) = (1 - r) * P_dino(c) / sum_out P_dino  for c outside it
    Evidence features: DINOv2 mass on the shortlist, DINOv2 top-1 probability,
    VLM top-1 probability, VLM margin.

ConformalSets
    Split conformal prediction (LAC score 1 - p_true). With n calib images the
    set contains the true class with probability >= 1 - alpha on new images
    from the same distribution. mondrian=True gives the guarantee per class.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _features(P_vlm, P_dino, short_mask):
    d_mass = (P_dino * short_mask).sum(1)
    d_top = P_dino.max(1)
    v = np.sort(P_vlm, 1)
    v_top, v_margin = v[:, -1], v[:, -1] - v[:, -2]
    return np.column_stack([np.log(d_mass + EPS), d_top, v_top, v_margin])


class ShortlistCorrector:
    def __init__(self):
        self.model = None

    def fit(self, P_vlm, P_dino, short_mask, y_idx):
        inside = short_mask[np.arange(len(y_idx)), y_idx].astype(int)
        X = _features(P_vlm, P_dino, short_mask)
        if inside.min() == inside.max():          # shortlist never (or always) missed on calib
            self.model = float(inside.mean())
        else:
            self.model = LogisticRegression(C=1.0, max_iter=1000).fit(X, inside)
        return self

    def recall(self, P_vlm, P_dino, short_mask):
        if isinstance(self.model, float):
            return np.full(len(P_vlm), self.model)
        return self.model.predict_proba(_features(P_vlm, P_dino, short_mask))[:, 1]

    def transform(self, P_vlm, P_dino, short_mask):
        r = self.recall(P_vlm, P_dino, short_mask)[:, None]
        inside = P_vlm * short_mask
        inside /= inside.sum(1, keepdims=True) + EPS
        out = P_dino * (1 - short_mask)
        out /= out.sum(1, keepdims=True) + EPS
        P = r * inside + (1 - r) * out
        return P / P.sum(1, keepdims=True)


class ConformalSets:
    def __init__(self, alpha=0.1, mondrian=False):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between zero and one")
        self.alpha, self.mondrian = alpha, mondrian
        self.qhat = None

    @staticmethod
    def _q(scores, alpha):
        n = len(scores)
        rank = int(np.ceil((n + 1) * (1 - alpha)))
        # The augmented conformal sample includes +infinity. With too little
        # calibration data, the required rank is beyond the observed sample;
        # all labels must be retained (LAC scores are bounded above by 1).
        if n == 0 or rank > n:
            return 1.0
        return float(np.sort(scores)[rank - 1])

    def fit(self, P, y_idx):
        s = 1 - P[np.arange(len(y_idx)), y_idx]
        if self.mondrian:
            self.qhat = [self._q(s[y_idx == c], self.alpha) if (y_idx == c).any() else 1.0
                         for c in range(P.shape[1])]
        else:
            self.qhat = self._q(s, self.alpha)
        return self

    def predict(self, P):
        """Boolean (n, C) membership matrix; never empty (top class always kept)."""
        q = np.asarray(self.qhat)
        S = (1 - P) <= q
        S[np.arange(len(P)), P.argmax(1)] = True
        return S

    def to_dict(self):
        return {"alpha": self.alpha, "mondrian": self.mondrian, "qhat": self.qhat}


def set_report(S, y_idx, classes):
    covered = S[np.arange(len(y_idx)), y_idx]
    size = S.sum(1)
    return {"coverage": round(float(covered.mean()), 4), "mean_set_size": round(float(size.mean()), 3),
            "singleton_share": round(float((size == 1).mean()), 4),
            "singleton_accuracy": round(float(covered[size == 1].mean()), 4) if (size == 1).any() else None,
            "per_class_coverage": {c: round(float(covered[y_idx == j].mean()), 3)
                                   for j, c in enumerate(classes) if (y_idx == j).any()}}
