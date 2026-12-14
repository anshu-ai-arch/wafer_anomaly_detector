"""Frozen CPU transfer benchmark on the INU scratch archive validation split."""
import argparse
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from experiments.part4_audit_external_sem import ROOT, FILE
from experiments.part4_scratch_geometry import central_ratio, section_ratio
from specagent.datasets import CarinthiaS
from specagent.embed import Embedder
from specagent.measure import measure_mask
from specagent.segmentation import PixelSegmenter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", type=json.loads, required=True)
    gate = parser.parse_args().gate
    torch.set_num_threads(4)
    ds = CarinthiaS()
    refs = ds.items[ds.items.split == "ref"]
    def training_pairs():
        for _, group in refs.groupby("label"):
            for i in group.sample(min(40, len(group)), random_state=42).id:
                im = ds.m.open_image(ds._paths[i])
                with Image.open(ds._masks[i]) as mask:
                    yield im, np.asarray(mask.convert("L"))[:, :im.width] > 0
    model = PixelSegmenter().fit(training_pairs())
    with urllib.request.urlopen(ROOT + FILE, timeout=60) as response:
        data = response.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2:
        raise ValueError("archive exceeds download limit")
    rows, images = [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(p for p in archive.namelist() if "/image/val/" in p and p.endswith(".jpeg")):
            with archive.open(name) as fd, Image.open(fd) as im:
                image = im.convert("RGB")
            with archive.open(name.replace("/image/", "/label/")) as fd, Image.open(fd) as im:
                # JPEG masks have compression noise. Use a fixed midpoint.
                truth = np.asarray(im.convert("L")) >= 128
            mask = model.mask(model.score(image), .8)
            oracle = measure_mask(truth).get("aspect_ratio", 0.)
            rows.append(dict(name=Path(name).name, mask_positive=bool(truth.any()), oracle=oracle,
                             baseline=measure_mask(mask).get("aspect_ratio", 0.),
                             trimmed=central_ratio(mask, .025), sectional=section_ratio(mask)))
            images.append(image)
    dino = Embedder("facebook/dinov2-base", "cpu")
    scores = expit(dino.images(images, batch=8) @ np.asarray(gate["coef"]) + gate["intercept"])
    for row, score in zip(rows, scores):
        row["dino_positive"] = bool(score >= gate["threshold"])
    summary = {"images": len(rows), "clean": sum(not r["mask_positive"] for r in rows),
               "clean_false_alarms": sum(not r["mask_positive"] and r["dino_positive"] for r in rows),
               "scratch_detected": sum(r["mask_positive"] and r["dino_positive"] for r in rows),
               "oracle_over_5": sum(r["oracle"] > 5 for r in rows)}
    for method in ("baseline", "trimmed", "sectional"):
        summary[method] = dict(tp=sum(r["oracle"] > 5 and r[method] > 5 for r in rows),
                               fp=sum(r["oracle"] <= 5 and r[method] > 5 for r in rows))
    Path("transfer.json").write_text(json.dumps(dict(
        source="INU ATI scratch archive", acquisition_verified_sem=False,
        clean_proxy="empty scratch mask, not certified defect-free",
        summary=summary, rows=rows), indent=2, allow_nan=False))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
