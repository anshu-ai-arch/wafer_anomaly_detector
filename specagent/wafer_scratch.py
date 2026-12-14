"""Detect scratch-like ridges and confirm their contrast on the native die grid."""
import numpy as np
from scipy import ndimage

from .measure import EIGHT

SCALES = (0.8, 1.4, 2.2)
FEATURE_COUNT = 6
HYSTERESIS_FEATURE_COUNT = 5


def scratch_ridge_features(wafer_map, *, hysteresis=False, low_ratio=.35):
    """Measure ridge strength, strip contrast and line support at the best seeds."""
    if hysteresis and not 0 < low_ratio < 1:
        raise ValueError("low_ratio must be between zero and one")
    wafer = np.asarray(wafer_map)
    if wafer.ndim != 2 or not np.isin(wafer, [0, 1, 2]).all():
        raise ValueError("expected a 2D wafer map with bins 0, 1, or 2")
    active = wafer > 0
    fail = wafer == 2
    if fail.sum() < 3:
        return np.zeros(FEATURE_COUNT + (HYSTERESIS_FEATURE_COUNT if hysteresis else 0))

    # Padding makes border support explicit even for maps cropped to valid dies.
    active = np.pad(active, 1)
    fail = np.pad(fail, 1)
    strength = np.zeros(active.shape)
    angle = np.zeros(active.shape)
    widths = np.zeros(active.shape)
    image = fail.astype(float)
    for sigma in SCALES:
        support = ndimage.gaussian_filter(active.astype(float), sigma, mode="constant")
        smoothed = ndimage.gaussian_filter(image, sigma, mode="constant")
        density = np.divide(smoothed, support, out=np.zeros_like(smoothed), where=support > .1)
        yy = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(2, 0))
        xx = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(0, 2))
        yx = sigma**2 * ndimage.gaussian_filter(density, sigma, order=(1, 1))
        delta = np.hypot(yy - xx, 2 * yx)
        across = (yy + xx - delta) / 2
        along = (yy + xx + delta) / 2
        ridge = np.maximum(-across - np.abs(along), 0)
        better = active & (support >= .65) & (ridge > strength)
        strength[better] = ridge[better]
        # The tangent is the eigenvector corresponding to the larger eigenvalue.
        angle[better] = (.5 * np.arctan2(2 * yx, yy - xx))[better]
        widths[better] = sigma

    connected = _connected_ridge_features(strength, fail, low_ratio) if hysteresis else None
    best = np.zeros(FEATURE_COUNT)
    half_length = max(4, min(18, round(min(wafer.shape) * .23)))
    span = half_length + 8
    for _ in range(8):
        y, x = np.unravel_index(np.argmax(strength), strength.shape)
        peak = strength[y, x]
        if peak <= 0:
            break
        y0, y1 = max(0, y - span), y + span + 1
        x0, x1 = max(0, x - span), x + span + 1
        dy, dx = np.ogrid[y0:min(y1, active.shape[0]), x0:min(x1, active.shape[1])]
        dy, dx = dy - y, dx - x
        cosine, sine = np.cos(angle[y, x]), np.sin(angle[y, x])
        along = dy * cosine + dx * sine
        across = -dy * sine + dx * cosine
        width = max(.65, widths[y, x] * .8)
        use = (np.abs(along) <= half_length) & active[y0:y1, x0:x1]
        center = use & (np.abs(across) <= width)
        left = use & (across >= 1.5 * width) & (across <= 3 * width)
        right = use & (across <= -1.5 * width) & (across >= -3 * width)
        values = fail[y0:y1, x0:x1]
        if min(center.sum(), left.sum(), right.sum()) >= half_length // 2 + 2:
            contrast = values[center].mean() - (values[left].mean() + values[right].mean()) / 2
            sections = np.linspace(-half_length, half_length + 1e-8, 7)
            occupied = np.histogram(along[center & values], bins=sections)[0] > 0
            continuity = occupied.mean()
            response = peak * max(float(contrast), 0) * continuity
            if response > best[0]:
                best = np.array([response, peak, contrast, continuity, width,
                                 (center & values).sum() / fail.sum()])
        strength[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0
    return np.concatenate((best, connected)) if hysteresis else best


def _seeded_ridges(strength, low, high):
    """Keep weak ridge pixels only when connected to a strong seed."""
    return ndimage.binary_propagation(
        strength >= high, structure=EIGHT, mask=strength >= low,
    )


def _connected_ridge_features(strength, fail, low_ratio):
    peak = strength.max()
    high = max(.045, .45 * peak)
    low = max(.018, low_ratio * high)
    kept = _seeded_ridges(strength, low, high)
    labels, count = ndimage.label(kept, EIGHT)
    best = np.zeros(HYSTERESIS_FEATURE_COUNT)
    for index, window in enumerate(ndimage.find_objects(labels, max_label=count), start=1):
        component = labels[window] == index
        points = np.argwhere(component)
        if len(points) < 3:
            continue
        centered = points - points.mean(axis=0)
        eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(points))
        length = np.ptp(centered @ axes[:, 1]) + 1
        width = np.ptp(centered @ axes[:, 0]) + 1
        elongation = 1 - np.sqrt(max(eigenvalues[0], 0) / eigenvalues[1])
        responses = strength[window][component]
        reached = (fail[window] & component).sum() / fail.sum()
        score = length * elongation * responses.mean()
        if score > best[0]:
            best[:] = score, length / max(strength.shape), width / length, reached, np.mean(responses < high)
    return best
