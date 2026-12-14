"""CPU supervised segmentation candidate. Uses reference masks, never query masks.

This is a separately disclosed mask-supervised arm, not a training-free VLM.
"""
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier


def features(image):
    g = np.asarray(image.convert('L') if hasattr(image, 'convert') else image, dtype=np.float32)
    if g.ndim != 2 or not np.isfinite(g).all():
        raise ValueError('finite grayscale image required')
    g = (g - np.median(g)) / max(float(np.std(g)), 1.)
    channels = [g]
    for sigma in (1, 3, 8, 20):
        smooth = ndi.gaussian_filter(g, sigma)
        channels += [smooth, g-smooth, ndi.gaussian_gradient_magnitude(g, sigma),
                     ndi.gaussian_laplace(g, sigma) * sigma**2]
    return np.stack(channels, -1)


class PixelSegmenter:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=48, max_depth=14,
            min_samples_leaf=8, max_features='sqrt', n_jobs=2, random_state=42)

    def fit(self, pairs, samples_per_class=600):
        rng = np.random.default_rng(42)
        X, y = [], []
        for image, mask in pairs:
            f = features(image).reshape(-1, 17)
            mask = np.asarray(mask, bool).ravel()
            if len(mask) != len(f):
                raise ValueError('mask/image geometry mismatch')
            for value in (False, True):
                ids = np.flatnonzero(mask == value)
                ids = rng.choice(ids, min(len(ids), samples_per_class), replace=False)
                X.append(f[ids]); y.append(np.full(len(ids), int(value)))
        self.model.fit(np.concatenate(X), np.concatenate(y))
        if len(self.model.classes_) != 2:
            raise ValueError('both foreground and background training pixels required')
        return self

    def score(self, image):
        f = features(image)
        flat = f.reshape(-1, f.shape[-1])
        # Bound temporary prediction memory.
        values = [self.model.predict_proba(flat[i:i+32768])[:, 1]
                  for i in range(0, len(flat), 32768)]
        return np.concatenate(values).reshape(f.shape[:2])

    @staticmethod
    def mask(score, threshold):
        lab, n = ndi.label(score >= threshold, np.ones((3, 3)))
        sizes = np.bincount(lab.ravel(), minlength=n+1)
        keep = sizes >= max(12, score.size*.0005)
        keep[0] = False
        return ndi.binary_fill_holes(keep[lab])
