"""WM-811K wafer bin maps (Kaggle qingyi/wm811k-wafer-map, CC0).
Die values: 0 = no die, 1 = passing die, 2 = failing die."""
import importlib, os, pickle, sys
import numpy as np
from PIL import Image

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]


def find_pickle(root="/kaggle/input"):
    for d, _, files in os.walk(root):
        for f in files:
            if f == "LSWMD.pkl":
                return os.path.join(d, f)
    raise FileNotFoundError("LSWMD.pkl not found under " + root)


class _Unpickler(pickle.Unpickler):
    """The file was pickled with a very old pandas; map removed module/class names."""

    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes")
        if module == "pandas.core.indexes.numeric":
            module = "pandas.core.indexes.base"
        if name in ("Int64Index", "Float64Index", "UInt64Index", "NumericIndex"):
            name = "Index"
        return super().find_class(module, name)


def _read(path):
    import pandas as pd
    errors = []
    try:
        return pd.read_pickle(path)
    except Exception as e:
        errors.append(repr(e))
    import pandas.core.indexes as pci
    sys.modules.setdefault("pandas.indexes", pci)
    for sub in ("base", "range", "multi", "category", "numeric"):
        try:
            sys.modules.setdefault(f"pandas.indexes.{sub}", importlib.import_module(f"pandas.core.indexes.{sub}"))
        except ImportError:
            sys.modules.setdefault(f"pandas.indexes.{sub}", pci.base)
    try:
        return pd.read_pickle(path)
    except Exception as e:
        errors.append(repr(e))
    try:
        with open(path, "rb") as f:
            return _Unpickler(f, encoding="latin1").load()
    except Exception as e:
        errors.append(repr(e))
    raise RuntimeError("could not read LSWMD.pkl: " + " | ".join(errors))


def load_labeled(path=None):
    """DataFrame of the labeled wafers: row (original index), waferMap, lot, label."""
    df = _read(path or find_pickle())

    def lab(x):
        x = np.asarray(x)
        return str(x.ravel()[0]) if x.size else None

    df = df.assign(label=[lab(x) for x in df["failureType"]], row=np.arange(len(df)))
    df = df[df["label"].isin(CLASSES)].rename(columns={"lotName": "lot"})
    return df[["row", "waferMap", "lot", "waferIndex", "label"]].reset_index(drop=True)


STYLES = {  # (off-wafer, passing die, failing die)
    "blue_yellow": ([0, 0, 0], [70, 130, 180], [255, 220, 0]),
    "red_on_grey": ([255, 255, 255], [200, 200, 200], [220, 0, 0]),
    "white_on_dark": ([0, 0, 0], [70, 70, 70], [255, 255, 255]),
}
LEGENDS = {
    "blue_yellow": "Wafer bin map. Black = outside the wafer, blue = passing die, yellow = failing die.",
    "red_on_grey": "Wafer bin map. White = outside the wafer, grey disc = passing dies, red = failing dies.",
    "white_on_dark": "Wafer bin map. Black = outside the wafer, dark grey disc = passing dies, white = failing dies.",
}


def denoise(wafer_map, min_neighbours=2):
    """Keep a failing die only if at least min_neighbours of its 8 neighbours also
    fail. Removes isolated random failures so clusters, rings and lines stand out."""
    wm = np.clip(np.asarray(wafer_map, dtype=np.int64), 0, 2)
    f = np.pad((wm == 2).astype(int), 1)
    n = sum(np.roll(np.roll(f, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))[1:-1, 1:-1]
    out = wm.copy()
    out[(wm == 2) & (n < min_neighbours)] = 1
    return out


def render(wafer_map, size=448, style="blue_yellow", smooth=False):
    """Wafer map as an RGB picture (see STYLES / LEGENDS for the colours).
    smooth=True resizes with bilinear filtering, which merges neighbouring
    failing dies into solid shapes instead of a grid of dots."""
    wm = np.clip(np.asarray(wafer_map, dtype=np.int64), 0, 2)
    pal = np.array(STYLES[style], dtype=np.uint8)
    return Image.fromarray(pal[wm]).resize((size, size), Image.BILINEAR if smooth else Image.NEAREST)


def load_split(caps=None, seed=0):
    """Labeled wafers with the project's fixed split: by lot (no lot in two
    splits) 50/20/30 ref/calib/test, then capped per class."""
    from .splits import cap_per_class, group_split
    df = load_labeled()
    df["split"] = group_split(df["lot"].values, seed=seed)
    df["split"] = cap_per_class(df["label"].values, df["split"].values,
                                caps or {"ref": 300, "calib": 100, "test": 200}, seed=seed)
    return df
