"""SEM defect-presence screening using existing frozen embeddings.

A positive screen does not validate a segmentation mask or its geometry.
Fit on reference examples, select the operating threshold on calibration only.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


class PresenceGate:
    def __init__(self, target_recall=0.99):
        if not 0 < target_recall <= 1:
            raise ValueError("target recall must be in (0, 1]")
        self.target_recall = target_recall
        self.model = None
        self.threshold = None

    def fit(self, X_ref, present_ref, X_calib, present_calib):
        y = np.asarray(present_ref, dtype=int)
        yc = np.asarray(present_calib, dtype=bool)
        if len(np.unique(y)) != 2 or len(np.unique(yc)) != 2:
            raise ValueError("reference and calibration must include clean and defective images")
        self.model = LogisticRegression(class_weight="balanced", max_iter=500).fit(X_ref, y)
        scores = self.model.predict_proba(X_calib)[:, 1]
        candidates = np.unique(np.r_[0., scores])
        valid = [t for t in candidates if (scores[yc] >= t).mean() >= self.target_recall]
        self.threshold = float(max(valid))
        return self

    def score(self, X):
        if self.model is None or self.threshold is None:
            raise ValueError("presence gate has not been fitted")
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.score(X) >= self.threshold

    def to_dict(self):
        if self.model is None or self.threshold is None:
            raise ValueError("presence gate has not been fitted")
        return {"target_calib_recall": self.target_recall, "threshold": self.threshold,
                "coef": self.model.coef_[0].tolist(), "intercept": float(self.model.intercept_[0]),
                "scope": "defect presence only; does not validate mask geometry"}
