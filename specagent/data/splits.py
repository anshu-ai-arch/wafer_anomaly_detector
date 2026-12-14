"""Fixed, reproducible splits: ref (examples the agent may learn from),
calib (confidence calibration / tuning), test (never looked at while building)."""
import hashlib
import numpy as np

NAMES = ("ref", "calib", "test")


def stratified_split(labels, fractions=(0.5, 0.2, 0.3), seed=0, min_class=30):
    """Per-class random split. Classes with < min_class images are marked 'rare'
    and kept out of the benchmark (too few to score reliably)."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    split = np.array(["rare"] * len(labels), dtype=object)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) < min_class:
            continue
        rng.shuffle(idx)
        a = int(round(len(idx) * fractions[0]))
        b = a + int(round(len(idx) * fractions[1]))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = NAMES
    return split


def group_split(groups, fractions=(0.5, 0.2, 0.3), seed=0):
    """Split by group (e.g. wafer lot) so no group appears in two splits."""
    cut_a, cut_b = fractions[0] * 100, (fractions[0] + fractions[1]) * 100
    out = []
    for g in groups:
        h = int(hashlib.md5(f"{seed}:{g}".encode()).hexdigest(), 16) % 100
        out.append(NAMES[0] if h < cut_a else NAMES[1] if h < cut_b else NAMES[2])
    return np.array(out, dtype=object)


def cap_per_class(labels, split, caps, seed=0):
    """Keep at most caps[split] items per (class, split); the rest become 'unused'."""
    labels, split = np.asarray(labels), np.array(split, dtype=object)
    rng = np.random.default_rng(seed)
    for c in np.unique(labels):
        for s, cap in caps.items():
            idx = np.flatnonzero((labels == c) & (split == s))
            if len(idx) > cap:
                split[rng.choice(idx, len(idx) - cap, replace=False)] = "unused"
    return split
