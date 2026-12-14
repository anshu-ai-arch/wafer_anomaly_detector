"""Replay a zero-calibration-error Loc gate over CPU-produced wafer scores."""
import json
from pathlib import Path

import pandas as pd

from experiments.wafer_loc_eval import score
from experiments.wafer_nine_class_audit import review_by_truth
from experiments.wafer_nine_class_gates import loc_gate
from specagent.wafer_geometry import WaferCandidate


def main():
    matches = list(Path("/kaggle/input").rglob("wafer_nine_gates_cases.jsonl"))
    if len(matches) != 1:
        raise ValueError("attach exactly one wafer gate evaluation output")
    source = matches[0].parent
    manifest = pd.read_csv(source / "wafer_nine_gates_manifest.csv")
    thresholds = json.loads((source / "wafer_nine_gates_eval.json").read_text())["arms"]["updated"]["thresholds"]
    baseline = []
    updated = []
    with matches[0].open() as file:
        for line in file:
            row = json.loads(line)
            (baseline if row["arm"] == "baseline" else updated).append(row)

    calibration = {"calib", "loc_calib"}
    tuning_cases = [row for row in baseline if row["cohort"] in calibration]
    cutoff, margin = loc_gate(tuning_cases, manifest[manifest.cohort.isin(calibration)],
                             target=1.0, max_margin=.65)
    if cutoff is None:
        raise ValueError("no Loc cutoff meets the tighter calibration rule")
    thresholds["Loc"] = cutoff
    print(f"Frozen Loc cutoff {cutoff}, minimum margin {margin}", flush=True)
    policy = WaferCandidate(None, thresholds, minimum_margins={"Loc": margin})
    report = {"thresholds": thresholds, "loc_minimum_margin": margin, "cohorts": {}}
    with Path("wafer_loc_stress_cases.jsonl").open("w") as out:
        for row in updated:
            if row["predicted_classes"] == ["Loc"]:
                probabilities = row["wafer_classifier"]["geometry_scores"]
                # Replay the candidate and its gate on the saved geometry scores.
                policy.geometry_scores = lambda wafer, filename: probabilities
                result = policy.label(None, None, row["image"])
                assert result["predicted_classes"] == row["predicted_classes"]
                row.update(route="review" if result["needs_review"] else "accepted_by_pipeline",
                           review_reasons=result["review_reasons"], wafer_classifier=result["wafer_classifier"])
            out.write(json.dumps(row) + "\n")
    for cohort, frame in manifest.groupby("cohort"):
        cases = [row for row in updated if row["cohort"] == cohort]
        metrics = score(cases, frame)
        metrics["review_by_truth"] = review_by_truth(cases, frame)
        report["cohorts"][cohort] = metrics
        print(cohort, metrics["accepted_accuracy"], metrics["reviewed"],
              metrics["accepted_by_predicted_class"]["Loc"], flush=True)
    Path("wafer_loc_stress_eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
