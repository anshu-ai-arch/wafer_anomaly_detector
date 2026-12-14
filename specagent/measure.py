"""Part 4: measurement tools. Code measures; the VLM does not guess sizes by eye.

SEM defects (Carinthia-S style)
    measure_mask(mask)            geometry of a binary defect mask
    estimate_mask(image)          defect mask found from the image alone (no
                                  ground truth), for deployment and for the
                                  oracle-vs-real comparison in Part 9
    sem_measurements(image, mask) both of the above, as one dict

Wafer bin maps (WM-811K style: 0 = off wafer, 1 = pass, 2 = fail)
    wafer_measurements(wm, k)     failing-die clusters (largest k) and global
                                  radial statistics

Every function returns plain floats/ints in a dict so the result can be shown
to the VLM as text, checked by the rule engine (Part 5) and stored in the
case file (Part 6).
"""
import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), int)


# ---------------------------------------------------------------- shape basics
def _shape(ys, xs):
    """Length/width from the principal axes of the pixel cloud (robust to rotation)."""
    if len(xs) < 2:
        return 1.0, 1.0, 0.0
    pts = np.column_stack([xs, ys]).astype(float)
    pts -= pts.mean(0)
    cov = np.cov(pts.T) + np.eye(2) * 1e-9
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    proj_major = pts @ major
    proj_minor = pts @ evecs[:, 0]
    length = float(proj_major.max() - proj_major.min() + 1)
    width = float(proj_minor.max() - proj_minor.min() + 1)
    angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180)
    return length, width, angle


def measure_mask(mask):
    """Geometry of the largest connected defect region in a binary mask."""
    m = np.asarray(mask, bool)
    h, w = m.shape
    lab, n = ndimage.label(m, EIGHT)
    if n == 0:
        return {"found": False, "n_regions": 0}
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    main = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(main)
    length, width, angle = _shape(ys, xs)
    filled = ndimage.binary_fill_holes(main)
    hull_area = _convex_area(ys, xs)
    return {
        "found": True,
        "n_regions": int(n),
        "area_px": int(main.sum()),
        "area_fraction": round(float(main.mean()), 5),
        "length_px": round(length, 1),
        "width_px": round(width, 1),
        "aspect_ratio": round(length / max(width, 1.0), 2),
        "orientation_deg": round(angle, 1),
        "solidity": round(float(filled.sum() / max(hull_area, 1.0)), 3),
        "centroid_x": round(float(xs.mean() / w), 3),
        "centroid_y": round(float(ys.mean() / h), 3),
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
    }


def _convex_area(ys, xs):
    """Area of the convex hull (monotone chain), in pixels."""
    pts = sorted(set(zip(xs.tolist(), ys.tolist())))
    if len(pts) < 3:
        return float(len(pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], float)
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) + len(hull) / 2 + 1


# ---------------------------------------------------------------- SEM
def estimate_mask(image, k=3.0, min_area_fraction=0.0005, work=256):
    """Defect mask from the image alone: pixels that differ strongly from the
    background, cleaned and reduced to sizeable regions. The background is a
    wide median filter (a quarter of the image) computed on a small copy, so
    large defects are not mistaken for background and big images stay fast.
    Returns an all-False mask when nothing stands out (e.g. "No visible defect")."""
    g = np.asarray(image.convert("L") if hasattr(image, "convert") else image, float)
    f = min(1.0, work / max(g.shape))
    small = ndimage.zoom(g, f, order=1) if f < 1 else g
    bg_small = ndimage.median_filter(small, size=max(15, min(small.shape) // 4))
    background = ndimage.zoom(bg_small, (g.shape[0] / bg_small.shape[0], g.shape[1] / bg_small.shape[1]), order=1) \
        if f < 1 else bg_small
    diff = np.abs(g - background)
    mad = np.median(np.abs(diff - np.median(diff))) + 1e-6
    m = diff > np.median(diff) + k * 1.4826 * mad
    m = ndimage.binary_opening(m, iterations=1)
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m, EIGHT)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= min_area_fraction * m.size))
    return keep


def estimate_mask_fast(image, k=3.0, min_area_fraction=0.0005, work=64):
    """Experimental coarse-background estimator; not validated for auto-labels.

    Only the background is downsampled. Thresholding retains original pixels
    and connected-component filtering preserves thin lines (no erosion).
    This is a separate candidate so the frozen estimator remains reproducible.
    """
    g = np.asarray(image.convert("L") if hasattr(image, "convert") else image, float)
    if g.ndim != 2 or min(g.shape) < 3 or not np.isfinite(g).all():
        raise ValueError("expected a finite 2D grayscale image at least 3x3")
    if k <= 0 or work < 4 or not 0 <= min_area_fraction <= 1:
        raise ValueError("invalid mask estimator parameters")
    f = min(1.0, work / max(g.shape))
    small = ndimage.zoom(g, f, order=1) if f < 1 else g
    bg = ndimage.median_filter(small, size=max(3, min(small.shape) // 4) | 1)
    background = ndimage.zoom(bg, (g.shape[0] / bg.shape[0], g.shape[1] / bg.shape[1]), order=1)
    diff = np.abs(g - background)
    med = np.median(diff)
    mad = np.median(np.abs(diff - med))
    m = diff > med + k * 1.4826 * max(mad, 1e-6)
    lab, n = ndimage.label(m, EIGHT)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= max(3, min_area_fraction * m.size)
    keep[0] = False
    return keep[lab]


class ReferenceMaskEstimator:
    """Experimental clean-reference background model, fitted on ref images only.

    Repeated scan shading is represented by a per-pixel median and robust noise
    scale. Images must come from the same aligned acquisition geometry. A mask
    remains unvalidated evidence, even when a clean reference model is available.
    """
    def __init__(self, k=4.0, min_area_fraction=0.0005):
        if k <= 0 or not 0 <= min_area_fraction <= 1:
            raise ValueError("invalid estimator parameters")
        self.k, self.min_area_fraction = k, min_area_fraction
        self.background = self.noise = None

    @staticmethod
    def _gray(image):
        g = np.asarray(image.convert("L") if hasattr(image, "convert") else image, dtype=np.float32)
        if g.ndim != 2 or not g.size or not np.isfinite(g).all():
            raise ValueError("expected a finite 2D grayscale image")
        return g - np.median(g)

    def fit(self, clean_reference_images):
        images = [self._gray(im) for im in clean_reference_images]
        if len(images) < 3 or len({im.shape for im in images}) != 1:
            raise ValueError("at least three aligned, same-sized clean references required")
        stack = np.stack(images)
        self.background = np.median(stack, axis=0)
        self.noise = np.maximum(1., 1.4826 * np.median(np.abs(stack - self.background), axis=0))
        return self

    def __call__(self, image):
        if self.background is None:
            raise ValueError("clean-reference estimator has not been fitted")
        g = self._gray(image)
        if g.shape != self.background.shape:
            raise ValueError("acquisition geometry differs from clean references")
        mask = np.abs(g - self.background) > self.k * self.noise
        lab, n = ndimage.label(mask, EIGHT)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        keep = sizes >= max(3, self.min_area_fraction * mask.size)
        keep[0] = False
        return keep[lab]


class AdaptiveReferenceMaskEstimator(ReferenceMaskEstimator):
    """Experimental robust illumination correction around a clean template.

    Fit smooth illumination and template amplitude on subsampled pixels with
    iteratively trimmed least squares. Defect masks never enter this fit.
    """
    def __call__(self, image):
        if self.background is None:
            raise ValueError("clean-reference estimator has not been fitted")
        g = self._gray(image)
        if g.shape != self.background.shape:
            raise ValueError("acquisition geometry differs from clean references")
        yy, xx = np.mgrid[-1:1:complex(g.shape[0]), -1:1:complex(g.shape[1])]
        basis = np.stack([np.ones_like(xx), xx, yy, xx*xx, xx*yy, yy*yy,
                          self.background], axis=-1)
        A = basis[::4, ::4].reshape(-1, 7)
        target = g[::4, ::4].ravel()
        keep = np.ones(len(target), bool)
        for _ in range(6):
            coef = np.linalg.lstsq(A[keep], target[keep], rcond=None)[0]
            residual = target - A @ coef
            centre = np.median(residual)
            scale = max(1., 1.4826 * np.median(np.abs(residual-centre)))
            keep = np.abs(residual-centre) <= 2.5 * scale
        residual = g - basis @ coef
        centre = np.median(residual)
        scale = max(1., 1.4826 * np.median(np.abs(residual-centre)))
        mask = np.abs(residual-centre) > self.k * np.maximum(scale, self.noise)
        lab, n = ndimage.label(mask, EIGHT)
        sizes = np.bincount(lab.ravel(), minlength=n+1)
        keep = sizes >= max(3, self.min_area_fraction*mask.size)
        keep[0] = False
        return keep[lab]


def sem_measurements(image, mask=None, *, estimator=estimate_mask):
    """Measured geometry. 'oracle' uses the given ground-truth mask (evaluation
    only); 'estimated' uses estimate_mask (what a deployed system has)."""
    estimated = measure_mask(estimator(image))
    estimated.update(source="estimated", reliable_for_rules=False,
                     reliability_reason="Image-only segmentation has not passed validation; geometry is a candidate, not verified defect evidence.")
    out = {"estimated": estimated}
    if mask is not None:
        out["oracle"] = measure_mask(mask)
        out["oracle"].update(source="oracle", reliable_for_rules=False,
                             reliability_reason="Ground-truth mask is for evaluation only.")
    return out


def reviewed_mask_measurements(mask, *, review_id):
    """Measure an independently approved binary mask.

    The caller supplies the review record ID from its review system. Evaluation
    masks and image-only estimates must use sem_measurements instead.
    """
    if not isinstance(review_id, str) or not review_id.strip():
        raise ValueError("reviewed masks require a review record ID")
    pixels = np.asarray(mask)
    if pixels.ndim != 2 or not pixels.size or not np.isin(pixels, [0, 1]).all():
        raise ValueError("reviewed mask must be a nonempty 2D binary array")
    evidence = measure_mask(pixels)
    return {
        **evidence,
        "source": "reviewed_mask",
        "review_id": review_id.strip(),
        "reliable_for_rules": evidence["found"],
        "units": {"aspect_ratio": "ratio", "length_px": "px", "width_px": "px",
                  "area_px": "px2", "area_fraction": "fraction"},
    }


# ---------------------------------------------------------------- wafer maps
def wafer_measurements(wm, k=5, min_cluster=3):
    """Geometry of failing-die clusters on a wafer bin map (0 off, 1 pass, 2 fail).

    Positions are normalised: radius 0 = wafer centre, 1 = wafer edge.
    """
    wm = np.asarray(wm)
    on = wm > 0
    fail = wm == 2
    n_on = int(on.sum())
    if n_on == 0:
        return {"found": False}
    ys, xs = np.nonzero(on)
    cy, cx = ys.mean(), xs.mean()
    R = max(np.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).max()), 1.0)
    rr = np.sqrt((np.arange(wm.shape[0])[:, None] - cy) ** 2 + (np.arange(wm.shape[1])[None, :] - cx) ** 2) / R

    # radial profile: fail rate in 5 rings of equal width
    ring = np.minimum((rr * 5).astype(int), 4)
    radial = [round(float(fail[on & (ring == b)].mean()) if (on & (ring == b)).any() else 0.0, 3) for b in range(5)]

    lab, n = ndimage.label(fail, EIGHT)
    sizes = ndimage.sum(fail, lab, range(1, n + 1)) if n else np.array([])
    order = np.argsort(-sizes)
    clusters = []
    for j in order[:k]:
        if sizes[j] < min_cluster:
            break
        cyy, cxx = np.nonzero(lab == j + 1)
        length, width, angle = _shape(cyy, cxx)
        r = rr[cyy, cxx]
        theta = np.sort(np.arctan2(cyy - cy, cxx - cx))
        # angular span = full circle minus the largest empty gap (handles the -pi/pi seam)
        gaps = np.diff(np.concatenate([theta, theta[:1] + 2 * np.pi]))
        arc = float(2 * np.pi - gaps.max()) if len(theta) > 1 else 0.0
        clusters.append({
            "size_dies": int(sizes[j]),
            "share_of_fails": round(float(sizes[j] / max(fail.sum(), 1)), 3),
            "radius_mean": round(float(r.mean()), 3),
            "radius_min": round(float(r.min()), 3),
            "radius_max": round(float(r.max()), 3),
            "touches_edge": bool(r.max() > 0.9),
            "contains_centre": bool(r.min() < 0.15),
            "aspect_ratio": round(length / max(width, 1.0), 2),
            "orientation_deg": round(angle, 1),
            "angular_span_deg": round(np.degrees(min(arc, 2 * np.pi)), 1),
        })
    return {
        "found": True,
        "fail_fraction": round(float(fail.sum() / n_on), 4),
        "n_clusters": int((sizes >= min_cluster).sum()) if n else 0,
        "largest_cluster_share": clusters[0]["share_of_fails"] if clusters else 0.0,
        "isolated_fail_share": round(float(sizes[sizes < min_cluster].sum() / max(fail.sum(), 1)), 3) if n else 0.0,
        "radial_fail_rate": radial,          # inner ring -> outer ring
        "clusters": clusters,
    }


def as_text(meas, kind):
    """Short human/VLM-readable sentence of the measurements."""
    if kind == "sem":
        m = meas.get("estimated", meas)
        if not m.get("found"):
            return "Measured: no distinct candidate region found; this does not establish absence of a defect."
        return (f"Unverified candidate region (do not use for automatic numeric rules): covers {m['area_fraction'] * 100:.2f}% of the image, "
                f"length {m['length_px']:.0f} px, width {m['width_px']:.0f} px, "
                f"length:width {m['aspect_ratio']:.1f}:1, solidity {m['solidity']:.2f}.")
    if not meas.get("found"):
        return "Measured: empty wafer map."
    s = (f"Measured: {meas['fail_fraction'] * 100:.1f}% of dies fail; {meas['n_clusters']} clusters; "
         f"fail rate inner->outer ring {meas['radial_fail_rate']}.")
    for i, c in enumerate(meas["clusters"][:3]):
        s += (f" Cluster {i + 1}: {c['size_dies']} dies, radius {c['radius_min']:.2f}-{c['radius_max']:.2f}, "
              f"length:width {c['aspect_ratio']:.1f}:1, spans {c['angular_span_deg']:.0f} deg"
              + (", touches edge" if c["touches_edge"] else "") + (", covers centre" if c["contains_centre"] else "") + ".")
    return s
