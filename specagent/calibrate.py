"""Calibration layer (Part 2): turn raw VLM option probabilities into honest ones.

Two steps, both fitted on the calib split only:

1. Letter-position debiasing. The options are shown in a random order per image,
   so on average every letter position should get the same probability. Any
   systematic preference (e.g. the model likes "A") shows up as an uneven mean
   over positions; we divide it out (prior correction, in the spirit of PriDe).
2. Temperature scaling. One number T so that stated confidence matches accuracy.

The fitted parameters are a small JSON dict, so the agent can load them at run
time without refitting.
"""
import json
import zlib

import numpy as np

from .eval.confidence import EPS, fit_temperature, scale


def option_order(image_id, ranked_classes):
    """Re-create the order in which options were shown (same rule as agent_eval.py):
    classes ranked by DINOv2 similarity, then permuted with a per-image seed."""
    perm = np.random.default_rng(zlib.crc32(str(image_id).encode())).permutation(len(ranked_classes))
    return [ranked_classes[j] for j in perm]


def position_probs(P, orders, classes):
    """P: (n, C) class probabilities; orders: per-image list of shown classes.
    Returns (n, k) probabilities by letter position (k = options shown)."""
    idx = {c: j for j, c in enumerate(classes)}
    return np.array([[P[i, idx[c]] for c in o] for i, o in enumerate(orders)])


class Calibrator:
    def __init__(self, letter_prior=None, temperature=1.0):
        self.letter_prior = None if letter_prior is None else np.asarray(letter_prior, float)
        self.temperature = float(temperature)

    # ---- fitting -------------------------------------------------------
    def fit(self, P, y_idx, orders=None, classes=None):
        """P: (n, C) raw probabilities on calib; y_idx: true class indices.
        orders/classes: when given, the letter-position prior is estimated too."""
        if orders is not None:
            Q = position_probs(P, orders, classes)
            prior = Q.mean(0)
            self.letter_prior = prior / prior.sum()
        self.temperature = fit_temperature(self.debias(P, orders, classes), y_idx)
        return self

    # ---- applying ------------------------------------------------------
    def debias(self, P, orders=None, classes=None):
        P = np.asarray(P, float)
        if self.letter_prior is None or orders is None:
            return P
        idx = {c: j for j, c in enumerate(classes)}
        out = P.copy()
        k = len(self.letter_prior)
        for i, o in enumerate(orders):
            for pos, c in enumerate(o[:k]):
                out[i, idx[c]] = P[i, idx[c]] / (self.letter_prior[pos] * k)
        return out / out.sum(1, keepdims=True)

    def transform(self, P, orders=None, classes=None):
        return scale(self.debias(P, orders, classes) + EPS, self.temperature)

    # ---- persistence ---------------------------------------------------
    def to_dict(self):
        return {"letter_prior": None if self.letter_prior is None else self.letter_prior.round(5).tolist(),
                "temperature": round(self.temperature, 5)}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("letter_prior"), d.get("temperature", 1.0))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
