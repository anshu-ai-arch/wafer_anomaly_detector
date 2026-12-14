"""CPU screening experiment using saved DINOv2 embeddings, no image/model loading.

Uses the full reference pool (not the earlier five-shot budget). Calib chooses
the threshold. Test only reports performance; no candidate selection on test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specagent.presence import PresenceGate


def main():
    root = Path(__file__).resolve().parent.parent
    data = np.load(root / "results/phase1/emb_carinthia_s_dinov2-base.npz", allow_pickle=True)
    X, y, split = data["X"].astype(float), data["y"].astype(str), data["split"]
    r, c = split == "ref", split == "calib"
    gate = PresenceGate().fit(X[r], y[r] != "6", X[c], y[c] != "6")
    scores = gate.score(X)
    pred = scores >= gate.threshold
    result = {"reference_count": int(r.sum()), "calibration_count": int(c.sum()),
              "warning": "Full reference pool; not comparable to five-shot baselines. Positive presence does not validate geometry.",
              "threshold": gate.threshold, "splits": {}}
    for name in ("calib", "test"):
        subset = split == name
        clean, defect = subset & (y == "6"), subset & (y != "6")
        result["splits"][name] = {"n": int(subset.sum()), "clean_n": int(clean.sum()),
                                  "defect_recall": float(pred[defect].mean()),
                                  "clean_false_positive_rate": float(pred[clean].mean()),
                                  "per_defect_class_recall": {cls: float(pred[subset & (y == cls)].mean())
                                                              for cls in sorted(set(y) - {"6"})}}
    out = root / "results/part4_presence_gate"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"id": data["key"], "split": split, "present_score": scores,
                  "candidate_present": pred}).to_csv(out / "scores.csv", index=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "gate.json").write_text(json.dumps(gate.to_dict(), indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
