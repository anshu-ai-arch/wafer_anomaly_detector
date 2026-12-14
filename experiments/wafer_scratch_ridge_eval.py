"""Compare geometry and ridge-augmented models on the fixed WM-811K lot split."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.wafer_fusion_eval import fit_model
from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features
from specagent.wafer_scratch import scratch_ridge_features


def extract(frame, extractor):
    start = perf_counter()
    values = [extractor(wafer) for wafer in frame.waferMap]
    return values, perf_counter() - start


def calibrate_threshold(scores, truth, budget):
    """Maximize recall subject to a shared calibration false-positive budget."""
    feasible = [threshold for threshold in np.unique(scores)
                if np.count_nonzero((scores >= threshold) & ~truth) <= budget]
    return float(min(feasible, default=np.nextafter(scores.max(), np.inf)))


def counts(selected, truth):
    return {"true_positives": int(np.count_nonzero(selected & truth)),
            "false_positives": int(np.count_nonzero(selected & ~truth)),
            "positives": int(truth.sum()), "negatives": int((~truth).sum())}


def matched_budget(scores, truth, ids, budget):
    """Retrospective ROC point, separate from the frozen operating threshold."""
    order = np.lexsort((ids, -scores))
    negatives = np.cumsum(~truth[order])
    end = np.searchsorted(negatives, budget, side="right")
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:end]] = True
    return counts(selected, truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hysteresis", action="store_true", help="include connected ridge features")
    parser.add_argument("--low-ratio", nargs="+", type=float, default=[])
    args = parser.parse_args()
    ratios = args.low_ratio or ([.35] if args.hysteresis else [])
    data = load_split()
    ref, calib, test = (data[data.split == key].copy() for key in ("ref", "calib", "test"))
    lot_sets = [set(frame.lot) for frame in (ref, calib, test)]
    if len(test) != 1614 or len(calib) != 825 or len(set.union(*lot_sets)) != sum(map(len, lot_sets)):
        raise ValueError("unexpected split size or lot overlap")
    baseline_times = []
    ridge_times = []
    frames = (ref, calib, test)
    baseline_features = []
    ridge_features = []
    connected_features = {ratio: [] for ratio in ratios}
    connected_times = {}
    test_truth = test.label.to_numpy() == "Scratch"
    calib_truth = calib.label.to_numpy() == "Scratch"
    budget = int((~calib_truth).sum() * .05)
    report = {"calibration_false_positive_budget": budget, "arms": {}}
    records = {int(row.row): {"truth": row.label} for row in test.itertuples()}
    test_scores = {}
    with threadpool_limits(limits=2):
        for frame in frames:
            base, elapsed = extract(frame, lambda wafer: wafer_features(wafer, local_clusters=True))
            extra, extra_elapsed = extract(frame, scratch_ridge_features)
            baseline_features.append(base)
            ridge_features.append([np.concatenate(pair) for pair in zip(base, extra)])
            baseline_times.append(elapsed)
            ridge_times.append(extra_elapsed)
            for ratio in ratios:
                connected, elapsed = extract(
                    frame, lambda wafer: scratch_ridge_features(wafer, hysteresis=True, low_ratio=ratio)
                )
                connected_features[ratio].append([np.concatenate(pair) for pair in zip(base, connected)])
                connected_times[ratio] = elapsed
        arms = [("geometry", baseline_features, 0), ("geometry_ridge", ridge_features, ridge_times[-1])]
        for ratio in ratios:
            name = "geometry_hysteresis" if ratio == .35 else f"hysteresis_{ratio:.2f}"
            arms.append((name, connected_features[ratio], connected_times[ratio]))
        for name, matrices, extra_time in arms:
            for frame, matrix in zip(frames, matrices):
                frame["features"] = matrix
            model = fit_model(ref, calib)
            index = list(model.classes_).index("Scratch")
            calib_scores = model.predict_proba(np.stack(calib.features))[:, index]
            cutoff = calibrate_threshold(calib_scores, calib_truth, budget)
            x_test = np.stack(test.features)
            start = perf_counter()
            probs = model.predict_proba(x_test)
            inference = perf_counter() - start
            predicted = model.classes_[probs.argmax(axis=1)]
            scores = probs[:, index]
            test_scores[name] = scores
            selected = scores >= cutoff
            feature_time = baseline_times[-1] + extra_time
            report["arms"][name] = {
                "threshold": cutoff, "calibration": counts(calib_scores >= cutoff, calib_truth),
                "calibration_macro_f1": f1_score(calib.label, model.predict(np.stack(calib.features)), average="macro"),
                "test": counts(selected, test_truth),
                "overall_accuracy": float(np.mean(predicted == test.label)),
                "macro_f1": f1_score(test.label, predicted, average="macro"),
                "scratch_auroc": roc_auc_score(test_truth, scores),
                "scratch_average_precision": average_precision_score(test_truth, scores),
                "feature_ms_per_wafer": feature_time * 1000 / len(test),
                "batched_inference_ms_per_wafer": inference * 1000 / len(test),
                "batched_total_ms_per_wafer": (feature_time + inference) * 1000 / len(test),
            }
            for wafer_id, label, probability in zip(test.row, predicted, scores):
                records[int(wafer_id)][name] = {"candidate": str(label), "scratch_score": float(probability)}
    if args.low_ratio:
        names = [name for name in report["arms"] if name.startswith("hysteresis_")]
        report["calibration_selected_ratio_arm"] = max(names, key=lambda name: (
            report["arms"][name]["calibration"]["true_positives"], report["arms"][name]["calibration_macro_f1"]
        ))
    matched_arm = "geometry_ridge" if ratios else "geometry"
    matched = report["arms"][matched_arm]["test"]["false_positives"]
    report["matched_test_false_positive_budget"] = matched
    for name, scores in test_scores.items():
        report["arms"][name]["matched_test"] = matched_budget(scores, test_truth, test.row.to_numpy(), matched)
    Path("wafer_scratch_ridge_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("wafer_scratch_ridge_cases.json").write_text(json.dumps(records) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
