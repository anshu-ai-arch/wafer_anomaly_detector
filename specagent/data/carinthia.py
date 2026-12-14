"""Carinthia-S: 4,591 real SEM defect images with masks, 6 unnamed classes.
Kofler & Hasic, Zenodo 10.5281/zenodo.16895427, CC BY 4.0."""
import pathlib, urllib.request, zipfile
import numpy as np
import pandas as pd
from PIL import Image

URL = "https://zenodo.org/api/records/16895427/files/data.zip/content"


def load(root="/kaggle/tmp/carinthia"):
    root = pathlib.Path(root)
    if not [c for c in root.rglob("*.csv") if not c.name.startswith("._")]:
        root.mkdir(parents=True, exist_ok=True)
        z = root / "data.zip"
        urllib.request.urlretrieve(URL, z)
        zipfile.ZipFile(z).extractall(root)
        z.unlink()
    csvs = [c for c in sorted(root.rglob("*.csv")) if "__MACOSX" not in c.parts and not c.name.startswith("._")]
    csv = csvs[0]
    df = pd.read_csv(csv, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if "label" not in df.columns:
        raise RuntimeError(f"unexpected csv {csv}: columns {list(df.columns)}; csvs {csvs}; "
                           f"top-level {[x.name for x in root.iterdir()]}; head {df.head(3).to_dict()}")
    df["label"] = df["label"].astype(str)
    df["image_path"] = [str(csv.parent / p) for p in df["image_path"]]
    df["mask_path"] = [str(csv.parent / p) for p in df["mask_path"]]
    return df


def open_image(path):
    """RGB image with the 3-pixel black border on the right removed."""
    im = Image.open(path).convert("RGB")
    return im.crop((0, 0, im.width - 3, im.height))


def mask_box(path):
    """Defect bounding box (x0, y0, x1, y1) and area fraction from the mask; None if empty."""
    m = np.array(Image.open(path).convert("L")) > 0
    if not m.any():
        return None, 0.0
    ys, xs = np.where(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), float(m.mean())
