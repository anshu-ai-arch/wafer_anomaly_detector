"""Calibrate using cached reference/calib embeddings; evaluate on cached test."""
import json
from pathlib import Path

import numpy as np


def calibrate(path):
    with np.load(path, allow_pickle=True) as data:
        features = data["X"].astype(np.float32)
        labels, split = data["y"], data["split"]
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(82)
    known = sorted(set(labels[split == "ref"]))
    ref_ids = np.concatenate([rng.choice(np.flatnonzero((split == "ref") & (labels == name)),
                                         size=5, replace=False) for name in known])
    reference = features[ref_ids]
    calibration = features[split == "calib"] @ reference.T
    threshold = float(np.quantile(calibration.max(axis=1), .05, method="lower"))
    similarities = features[split == "test"] @ reference.T
    truth = labels[split == "test"]
    proxy = {}
    for name in known:
        matches = truth == name
        if matches.any():
            unseen_scores = similarities[matches][:, labels[ref_ids] != name].max(axis=1)
            proxy[str(name)] = {"n": int(matches.sum()), "flag_rate": float((unseen_scores < threshold).mean())}
    return {"threshold": threshold, "calibration_n": len(calibration), "test_n": len(similarities),
            "reference_per_class": 5, "reference_indices": ref_ids.tolist(),
            "calibration_known_flag_rate": float((calibration.max(axis=1) < threshold).mean()),
            "test_known_flag_rate": float((similarities.max(axis=1) < threshold).mean()),
            "held_out_class_proxy": proxy, "source": path.name}


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    out = root / "part11_novelty"
    out.mkdir(exist_ok=True)
    runs = {dataset: calibrate(root / "phase1" / f"emb_{dataset}_dinov2-base.npz")
            for dataset in ("carinthia_s", "wm811k")}
    (out / "calibration.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    for dataset, row in runs.items():
        print(dataset, row["threshold"], row["test_known_flag_rate"])


if __name__ == "__main__":
    main()
