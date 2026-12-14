"""Numerical features for a wafer-specific classification head."""
import numpy as np
from scipy import ndimage

from collections.abc import Mapping

from .measure import EIGHT


def _shape(points):
    """Return major and minor spread and elongation of normalized coordinates."""
    centered = points - points.mean(axis=0)
    minor, major = np.sqrt(np.maximum(
        np.linalg.eigvalsh(centered.T @ centered / len(points)), 0
    ))
    return major, minor, (major - minor) / max(major, 1e-8)


def wafer_features(wafer_map, *, local_clusters=False):
    """Measure position, density, connectivity and line shape on the original grid."""
    wafer = np.asarray(wafer_map)
    if wafer.ndim != 2 or not np.isin(wafer, [0, 1, 2]).all() or not (wafer > 0).any():
        raise ValueError("expected a 2D wafer map with at least one die")
    active = wafer > 0
    fail = wafer == 2
    coordinates = np.argwhere(active)
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    scale = np.maximum((high - low) / 2, 1)
    grid = np.moveaxis(np.indices(wafer.shape), 0, -1)
    normalized = (grid - (high + low) / 2) / scale
    radius = np.linalg.norm(normalized, axis=-1)
    edge = ndimage.distance_transform_edt(np.pad(active, 1))[1:-1, 1:-1]
    features = [fail.sum() / active.sum()]
    for bands, boundaries in ((radius, (.25, .5, .7, .85, 1.0)),
                              (edge / scale.min(), (.08, .16, .30, .55))):
        region = np.digitize(bands, boundaries)
        for index in range(len(boundaries) + 1):
            mask = (region == index) & active
            count = (mask & fail).sum()
            features.extend((count / max(mask.sum(), 1), count / max(fail.sum(), 1)))

    angle = np.arctan2(normalized[..., 0], normalized[..., 1])
    sector = np.digitize(angle, np.linspace(-np.pi, np.pi, 9)[1:-1])
    density = []
    for index in range(8):
        mask = active & (sector == index)
        density.append((fail & mask).sum() / max(mask.sum(), 1))
    features.extend(sorted(density))
    labels, count = ndimage.label(fail, EIGHT)
    sizes = np.bincount(labels[fail], minlength=count + 1)
    total = max(fail.sum(), 1)
    features.extend((count / total, np.count_nonzero(sizes == 1) / total))
    for points in [normalized[fail]] + [
        normalized[labels == index] for index in np.argsort(sizes[1:])[::-1][:3] + 1
    ]:
        if len(points):
            features.extend((len(points) / total, np.linalg.norm(points.mean(axis=0)), *_shape(points)))
        else:
            features.extend([0.0] * 5)
    features.extend([0.0] * (5 * max(0, 3 - count)))
    if local_clusters:
        features.extend(_local_cluster_features(fail, active, normalized, edge / scale.min()))
    return np.asarray(features, dtype=float)


def _local_cluster_features(fail, active, normalized, edge):
    """Describe dense neighborhoods even when individual failed dies are disconnected."""
    values = []
    fail_count = max(int(fail.sum()), 1)
    radius = np.linalg.norm(normalized, axis=-1)
    for sigma in (0.9, 1.8, 3.6):
        density = ndimage.gaussian_filter(fail.astype(float), sigma, mode="constant")
        support = ndimage.gaussian_filter(active.astype(float), sigma, mode="constant")
        density = np.divide(density, support, out=np.zeros_like(density), where=active)
        peak = density.max()
        core = active & (density >= max(0.12, peak * 0.55))
        labels, count = ndimage.label(core, EIGHT)
        values.extend((peak, count, core.sum() / active.sum(), (core & fail).sum() / fail_count))
        if not count:
            values.extend([0.0] * 9)
            continue
        strongest = labels == labels[np.unravel_index(density.argmax(), density.shape)]
        points = normalized[strongest]
        center = np.average(points, axis=0, weights=density[strongest])
        offset = np.linalg.norm(center)
        values.extend((offset, edge[strongest].min(), edge[strongest].mean(),
                       radius[strongest].min(), (fail & strongest).sum() / fail_count,
                       density[strongest].mean(), *_shape(points)))
    return values


def wafer_probabilities(model, wafer_map, *, local_clusters=False):
    """Map model scores to the classifier's actual class order."""
    scores = model.predict_proba(wafer_features(wafer_map, local_clusters=local_clusters)[None, :])[0]
    return dict(zip(model.classes_, scores, strict=True))


def _score_total(scores):
    """Validate a score provider before its output can affect review routing."""
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("wafer scores must be a nonempty mapping")
    try:
        valid = all(isinstance(label, str) and np.isscalar(value) and np.isfinite(value) and value >= 0
                    for label, value in scores.items())
        total = sum(scores.values())
    except (TypeError, ValueError) as exc:
        raise ValueError("wafer scores must be numeric scalars") from exc
    if not valid or not np.isfinite(total) or total <= 0:
        raise ValueError("wafer scores must be finite and nonnegative with a positive total")
    return total


def fuse_wafer_scores(geometry, qwen, weight):
    """Mix full-class score distributions using a calibration-selected weight."""
    geometry_total, qwen_total = _score_total(geometry), _score_total(qwen)
    if not 0 <= weight <= 1 or set(geometry) != set(qwen):
        raise ValueError("wafer fusion requires matching classes and a weight in [0, 1]")
    return {name: (1 - weight) * geometry[name] / geometry_total + weight * qwen[name] / qwen_total
            for name in geometry}


class WaferCandidate:
    """Supply a wafer candidate and a confidence-based review decision."""

    def __init__(self, model, threshold, *, qwen_scores=None, qwen_weight=0.0, local_clusters=False,
                 minimum_margins=None, loc_verifier=None, loc_verifier_threshold=None):
        if not 0 <= qwen_weight <= 1 or (qwen_weight and qwen_scores is None):
            raise ValueError("a nonzero Qwen weight requires a score provider")
        thresholds = threshold.values() if isinstance(threshold, Mapping) else (threshold,)
        if any(value is not None and not 0 <= value <= 1 for value in thresholds):
            raise ValueError("wafer review thresholds must be in [0, 1]")
        self.minimum_margins = dict(minimum_margins or {})
        if any(not 0 <= value <= 1 for value in self.minimum_margins.values()):
            raise ValueError("wafer score margins must be in [0, 1]")
        if loc_verifier is not None and (loc_verifier_threshold is None
                                         or not 0 <= loc_verifier_threshold <= 1):
            raise ValueError("Loc verifier requires a calibrated threshold in [0, 1]")
        self.loc_verifier = loc_verifier
        self.loc_verifier_threshold = loc_verifier_threshold
        self.local_clusters = local_clusters
        self.model = model
        self.threshold = threshold
        self.qwen_scores = qwen_scores
        self.qwen_weight = qwen_weight

    def geometry_scores(self, wafer_map, filename):
        return wafer_probabilities(self.model, wafer_map, local_clusters=self.local_clusters)

    def label(self, wafer_map, image, filename):
        geometry = self.geometry_scores(wafer_map, filename)
        scores = geometry
        if not np.isclose(_score_total(geometry), 1.0, rtol=0, atol=1e-6):
            raise ValueError("wafer geometry probabilities must sum to one")
        if self.qwen_weight:
            scores = fuse_wafer_scores(geometry, self.qwen_scores(image, filename), self.qwen_weight)
        candidate = max(scores, key=scores.get)
        confidence = float(scores[candidate])
        threshold = (self.threshold.get(candidate) if isinstance(self.threshold, Mapping)
                     else self.threshold)
        reasons = []
        if threshold is None or confidence < threshold:
            reasons.append("wafer confidence below calibrated acceptance threshold")
        min_margin = self.minimum_margins.get(candidate)
        margin = None
        if min_margin is not None:
            runner_up = max((score for label, score in scores.items() if label != candidate), default=0)
            margin = float(confidence - runner_up)
            if margin < min_margin:
                reasons.append("wafer candidate and runner-up are too close")
        verification = None
        if candidate == "Loc" and threshold is not None and reasons and self.loc_verifier is not None:
            verification = self._verify_loc(wafer_map, filename)
            if verification["outcome"] == "confirmed":
                reasons.clear()
        return {
            "predicted_classes": [candidate], "confidence": confidence, "needs_review": bool(reasons),
            "review_reasons": reasons,
            "wafer_classifier": {
                "geometry_scores": geometry, "candidate_scores": scores,
                "qwen_weight": self.qwen_weight, "acceptance_threshold": threshold,
                **({"score_margin": margin, "minimum_margin": min_margin}
                   if min_margin is not None else {}),
                **({"loc_verification": verification} if verification is not None else {}),
            },
        }


    def _verify_loc(self, wafer_map, filename):
        try:
            score = float(self.loc_verifier(wafer_map, filename))
            if not 0 <= score <= 1:
                raise ValueError("invalid Loc verifier score")
        except (ValueError, TypeError, KeyError, OSError):
            return {"outcome": "unavailable", "threshold": self.loc_verifier_threshold}
        return {"outcome": "confirmed" if score >= self.loc_verifier_threshold else "review",
                "score": score, "threshold": self.loc_verifier_threshold}


class SavedScoreWaferCandidate(WaferCandidate):
    """Use a frozen score manifest through the normal orchestrator path.

    This adapter is intentionally model-free: the manifest must be produced by
    a separately evaluated checkpoint and contains one full class distribution
    per filename. It makes CLI replay and deployment wiring explicit without
    silently retraining or inventing a model artifact.
    """

    def __init__(self, scores, threshold, **kwargs):
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError("saved wafer scores must be a nonempty mapping")
        self.saved_scores = {str(name): dict(values) for name, values in scores.items()}
        super().__init__(None, threshold, **kwargs)

    def geometry_scores(self, wafer_map, filename):
        try:
            return self.saved_scores[str(filename)]
        except KeyError as exc:
            raise ValueError(f"no saved wafer scores for {filename}") from exc
