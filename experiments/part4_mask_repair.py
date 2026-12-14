"""CPU-only SEM candidate comparison. Raw images and masks stay on Kaggle.

Development uses ref/calib only; --test is an explicit, separate evaluation.
No fitted weights, images or masks are written to the output directory.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from specagent.datasets import CarinthiaS
from specagent.measure import estimate_mask, estimate_mask_fast, measure_mask, ReferenceMaskEstimator
from specagent.measure import AdaptiveReferenceMaskEstimator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fast-only", action="store_true", help="diagnose candidate without repeating slow baseline")
    ap.add_argument("--reference", action="store_true", help="also fit a clean background using only reference images")
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--calib-only", action="store_true")
    args = ap.parse_args()
    ds = CarinthiaS()
    reference_estimator = None
    if args.reference:
        clean = ds.items[(ds.items.split == "ref") & (ds.items.label == "No visible defect")]
        cls = AdaptiveReferenceMaskEstimator if args.adaptive else ReferenceMaskEstimator
        reference_estimator = cls().fit(ds.m.open_image(ds._paths[i]) for i in clean.id)
        print(f"Background fit on {len(clean)} clean reference images only", flush=True)
    items = ds.items[ds.items.split.isin(["test"] if args.test else ["ref", "calib"])]
    if args.calib_only:
        if args.test:
            raise ValueError("--calib-only and --test are mutually exclusive")
        items = items[items.split == "calib"]
    if args.smoke:
        items = items.groupby(["label", "split"]).head(3)
    rows = []
    for j, row in enumerate(items.itertuples(index=False)):
        im = ds.m.open_image(ds._paths[row.id])
        gt = np.asarray(Image.open(ds._masks[row.id]).convert("L"))[:, :im.width] > 0
        oracle = measure_mask(gt)
        methods = [("fast_candidate", estimate_mask_fast)] if args.fast_only else [("baseline", estimate_mask), ("fast_candidate", estimate_mask_fast)]
        if reference_estimator is not None:
            methods.append(("adaptive_reference_candidate" if args.adaptive else "clean_reference_candidate", reference_estimator))
        for name, estimator in methods:
            t = time.perf_counter()
            mask = estimator(im)
            measurement = measure_mask(mask)
            seconds = time.perf_counter() - t
            union = (mask | gt).sum()
            rows.append({"id": row.id, "label": row.label, "split": row.split, "method": name,
                         "seconds": seconds, "iou": float((mask & gt).sum() / union) if union else 1.,
                         "found": measurement["found"], "aspect_ratio": measurement.get("aspect_ratio"),
                         "oracle_aspect_ratio": oracle.get("aspect_ratio"),
                         "area_fraction": measurement.get("area_fraction"),
                         "bbox": json.dumps(measurement.get("bbox")),
                         "image_width": im.width, "image_height": im.height,
                         "edge_means": json.dumps([float(np.asarray(im.convert("L"))[s].mean()) for s in
                                                   [(slice(0, 3), slice(None)), (slice(-3, None), slice(None)),
                                                    (slice(None), slice(0, 3)), (slice(None), slice(-3, None))]])})
        if j % 25 == 0:
            print(f"SEM comparison {j + 1}/{len(items)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("mask_comparison.csv", index=False)
    summary = []
    for (method, split, label), group in df.groupby(["method", "split", "label"]):
        summary.append({"method": method, "split": split, "label": label, "n": len(group),
                        "found_rate": float(group.found.mean()), "median_iou": float(group.iou.median()),
                        "aspect_over_5_rate": float((group.aspect_ratio > 5).mean()),
                        "median_seconds": float(group.seconds.median())})
    result = {"smoke": args.smoke, "test_evaluation": args.test, "auto_rules_enabled": False,
              "clean_reference_count": len(clean) if args.reference else 0,
              "reference_warning": "Ref clean-image evaluation is in-sample; calib/test are held out. Full-reference budget, not five-shot.",
              "summary": summary}
    with open("summary.json", "w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
