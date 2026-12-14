"""Retrospective presence-filter ablation on saved outputs. CPU, no images."""
import json
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    source = root / "part4_supervised_mask"
    selected = json.loads((source / "selection.json").read_text())["selected"]["threshold"]
    masks = pd.read_csv(source / "measurements.csv")
    scores = pd.read_csv(root / "part4_presence_gate/scores.csv")
    masks = masks[masks.threshold == selected]
    rows = masks.merge(scores, on=["id", "split"], validate="one_to_one")
    if len(rows) != len(masks):
        raise ValueError("missing presence score")
    calib = rows[rows.split == "calib"]
    # Midpoint of the narrowest gap between observed clean and defect scores.
    clean_max = calib.loc[calib.label == "No visible defect", "present_score"].max()
    defect_min = calib.loc[calib.label != "No visible defect", "present_score"].min()
    if not clean_max < defect_min:
        raise ValueError("calibration scores overlap")
    threshold = float((clean_max + defect_min) / 2)
    rows["kept"] = rows.found & (rows.present_score >= threshold)
    report = []
    for (split, label), group in rows.groupby(["split", "label"]):
        oracle = group.oracle_aspect > 5
        estimated = group.kept & (group.aspect > 5)
        report.append(dict(split=split, label=label, count=len(group),
                           masks_before=int(group.found.sum()), masks_after=int(group.kept.sum()),
                           ratio_positive=int(estimated.sum()), oracle_positive=int(oracle.sum()),
                           ratio_true_positive=int((estimated & oracle).sum())))
    output = dict(presence_threshold=threshold, retrospective=True, summary=report)
    result = source / "presence_ablation.json"
    result.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
