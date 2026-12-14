"""Part 4 check on real data (Kaggle, CPU only: uses no GPU quota).

Carinthia-S: measure every ref/calib/test image twice - with the ground-truth
mask (oracle) and with the mask the code finds itself (estimated) - and report
how well they agree, per class. Typical class values are taken from the ref
split only (fixes the earlier leak where card thresholds used test medians).

WM-811K: cluster measurements for every ref/calib/test wafer, per-class medians.

Writes measurements.csv (one row per image, numbers only) + summary.json/md.

    python tools/kaggle_run.py experiments/part4_measure_check.py --name specagent-p4-measure \
        --datasets qingyi/wm811k-wafer-map --no-gpu --out results/part4_measure
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from specagent import datasets
from specagent.measure import estimate_mask, measure_mask, wafer_measurements

SMOKE = "--smoke" in sys.argv
KEYS = ["found", "area_fraction", "length_px", "width_px", "aspect_ratio", "solidity", "n_regions"]


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def carinthia():
    ds = datasets.get("carinthia_s")
    items = ds.items.groupby(["label", "split"]).head(3) if SMOKE else ds.items
    rows = []
    for k, (i, label, split) in enumerate(items[["id", "label", "split"]].itertuples(index=False)):
        im = ds.m.open_image(ds._paths[i])
        gt = np.array(Image.open(ds._masks[i]).convert("L")) > 0
        gt = gt[:, : im.width]                      # same right-border crop as the image
        est = estimate_mask(im)
        o, e = measure_mask(gt), measure_mask(est)
        r = {"id": i, "label": label, "split": split, "mask_iou": round(iou(gt, est), 3)}
        r |= {f"oracle_{key}": o.get(key) for key in KEYS} | {f"est_{key}": e.get(key) for key in KEYS}
        rows.append(r)
        if k % 500 == 0:
            print(f"carinthia {k}/{len(items)}", flush=True)
    return pd.DataFrame(rows)


def wafer():
    ds = datasets.get("wm811k")
    items = ds.items.groupby(["label", "split"]).head(3) if SMOKE else ds.items
    rows = []
    for i, label, split in items[["id", "label", "split"]].itertuples(index=False):
        m = wafer_measurements(ds._maps[i])
        c = m["clusters"][0] if m.get("clusters") else {}
        rows.append({"id": i, "label": label, "split": split, "fail_fraction": m.get("fail_fraction"),
                     "n_clusters": m.get("n_clusters"), "largest_cluster_share": m.get("largest_cluster_share"),
                     "isolated_fail_share": m.get("isolated_fail_share"),
                     **{f"radial_{b}": v for b, v in enumerate(m.get("radial_fail_rate", [None] * 5))},
                     **{f"c1_{k}": v for k, v in c.items()}})
    return pd.DataFrame(rows)


def main():
    t = time.time()
    summary = {}
    sem = carinthia()
    sem.to_csv("measurements_carinthia.csv", index=False)
    ref = sem[sem.split == "ref"]
    summary["carinthia"] = {
        "n": len(sem),
        "ref_medians_by_class": ref.groupby("label")[["oracle_area_fraction", "oracle_aspect_ratio", "oracle_solidity",
                                                       "est_area_fraction", "est_aspect_ratio"]].median().round(4).to_dict("index"),
        "estimated_found_rate_by_class": sem.groupby("label")["est_found"].mean().round(3).to_dict(),
        "mask_iou_median_by_class": sem.groupby("label")["mask_iou"].median().round(3).to_dict(),
        "aspect_ratio_spearman_oracle_vs_est": round(float(sem[["oracle_aspect_ratio", "est_aspect_ratio"]].corr("spearman").iloc[0, 1]), 3),
        "share_aspect_over_5_oracle_by_class": sem.groupby("label")["oracle_aspect_ratio"].apply(lambda s: float((s > 5).mean())).round(3).to_dict(),
        "share_aspect_over_5_est_by_class": sem.groupby("label")["est_aspect_ratio"].apply(lambda s: float((s > 5).mean())).round(3).to_dict(),
    }
    wm = wafer()
    wm.to_csv("measurements_wm811k.csv", index=False)
    num = ["fail_fraction", "n_clusters", "largest_cluster_share", "isolated_fail_share", "c1_radius_mean",
           "c1_aspect_ratio", "c1_angular_span_deg", "c1_touches_edge", "c1_contains_centre"]
    summary["wm811k"] = {"n": len(wm), "ref_medians_by_class":
                         wm[wm.split == "ref"].groupby("label")[num].median(numeric_only=True).round(3).to_dict("index")}
    summary["seconds"] = round(time.time() - t)
    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
