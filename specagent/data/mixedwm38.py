"""MixedWM38: about 38,000 wafer maps (52x52) with up to four defect patterns
on one wafer (Wang et al., IEEE TSM 2020; Kaggle co1d7era/mixedtype-wafer-defect-datasets).
Part of the data was generated with a GAN by the authors. License: copyright of
the authors, so it is used for internal evaluation only.
Die values: 0 = no die, 1 = passing die, 2 = failing die."""
import os
import numpy as np

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]  # order of the label vector


def load(root="/kaggle/input"):
    for d, _, files in os.walk(root):
        if "Wafer_Map_Datasets.npz" in files:
            z = np.load(os.path.join(d, "Wafer_Map_Datasets.npz"))
            return np.clip(z["arr_0"], 0, 2).astype(np.int8), z["arr_1"].astype(np.int8)
    raise FileNotFoundError("Wafer_Map_Datasets.npz not found under " + root)


def sample_split(Y, n_ref=300, n_calib=300, n_test=600, seed=0):
    """Random disjoint ref/calib/test index sets, balanced over the number of
    patterns per wafer (0, 1, 2, 3+) so mixed wafers are well represented."""
    rng = np.random.default_rng(seed)
    k = np.minimum(Y.sum(1), 3)
    out = {"ref": [], "calib": [], "test": []}
    for g in range(4):
        idx = rng.permutation(np.flatnonzero(k == g))
        a, b, c = n_ref // 4, n_calib // 4, n_test // 4
        out["ref"] += idx[:a].tolist(); out["calib"] += idx[a:a + b].tolist(); out["test"] += idx[a + b:a + b + c].tolist()
    return {s: np.array(v) for s, v in out.items()}
