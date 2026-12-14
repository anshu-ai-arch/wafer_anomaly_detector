"""Verify final per-image records, then refresh the local report and demo."""
import json
from pathlib import Path

from experiments.part8_score_cases import score_cases
from specagent.review_report import render_review

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part15_final"
MARKER = "<!-- step-15-final-evaluation -->"


def verify(summary):
    if set(summary["datasets"]) != {"carinthia_s", "wm811k"}:
        raise ValueError("both dataset outputs are required")
    verified = {}
    for name, data in summary["datasets"].items():
        rows = [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines()]
        truth = {row["image"]: row["truth"] for row in rows}
        groups = [set(data[key]) for key in ("reference_ids", "calibration_ids", "test_ids")]
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("overlapping dataset splits")
        if groups[2] != set(truth) or len(rows) != (12 if name == "carinthia_s" else 27):
            raise ValueError("incorrect test sample")
        metrics = score_cases(rows, truth)
        metrics["candidate_correct"] = sum(row["predicted_classes"] == row["truth"] for row in rows)
        if metrics != data["metrics"]:
            raise ValueError("summary and case logs disagree")
        if name == "carinthia_s" and any(row["route"] != "review" or
                                       row["measurement_source"] != "estimated" for row in rows):
            raise ValueError("unverified SEM routed incorrectly")
        verified[name] = (metrics, rows)
    return verified


def main():
    summary = json.loads((OUT / "final_eval.json").read_text())
    verified = verify(summary)
    lines = [
        "## Step 15 final Kaggle evaluation", "",
        "Qwen3.5-4B evaluated 39 class-balanced test-split cases in a single Kaggle job. "
        "The configuration used five references per class, fixed shortlists, a candidate "
        "confidence floor of 0.85, and a novelty threshold fitted separately for each dataset "
        "on its calibration split. Wafer maps used cluster colors and unordered rules.", "",
        "| Dataset | Candidate accuracy | Reviewed | Auto-accepted accuracy | Wrong accepts |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, (m, _) in verified.items():
        accepted = f"{m['accepted'] - m['incorrect_accepts']}/{m['accepted']}" if m["accepted"] else "—"
        lines.append(f"| {name} | {m['candidate_correct']}/{m['total']} | "
                     f"{m['reviewed']}/{m['total']} | {accepted} | {m['incorrect_accepts']} |")
    lines += ["", "Every unverified SEM image was routed to review. Because the evaluation is "
              "small and class-balanced, the results describe this sample. Accepted accuracy "
              "is undefined for any dataset with zero accepts.", "",
              f"Script elapsed time: {summary['elapsed_seconds']:.1f} seconds. Counts were "
              "recomputed from case records, and reference, calibration, and test IDs were checked for overlap.", ""]
    report = ROOT / "reports" / "Evaluation report.md"
    old = report.read_text(encoding="utf-8").split(MARKER, 1)[0].rstrip()
    report.write_text(old + "\n\n" + MARKER + "\n\n" + "\n".join(lines), encoding="utf-8")
    for name, (_, rows) in verified.items():
        view = render_review(f"Final evaluation · {name}", rows)
        (OUT / f"{name}_review.html").write_text(view, encoding="utf-8")
    (OUT / "verified_metrics.json").write_text(json.dumps(
        {name: metrics for name, (metrics, _) in verified.items()}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
