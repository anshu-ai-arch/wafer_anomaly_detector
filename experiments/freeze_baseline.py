"""Part 1: freeze the baseline every later part is compared against.

Reads the saved predictions (CPU only, no GPU, no data download) and writes
results/baseline/baseline.json + baseline.md with accuracy, macro-F1, ECE and
mean confidence per dataset, arm and split.

    python experiments/freeze_baseline.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specagent.eval.metrics import ece, summarize

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "carinthia_s": ROOT / "results/sem_agent/predictions.csv",
    "wm811k": ROOT / "results/wm_agent_r4/predictions.csv",
}
OUT = ROOT / "results/baseline"


def rows_for(dataset, path):
    df = pd.read_csv(path)
    classes = sorted(df["label"].unique())
    out = []
    for (arm, split), g in df.groupby(["arm", "split"]):
        s = summarize(g["label"].tolist(), g["pred"].tolist(), classes)
        correct = (g["label"] == g["pred"]).to_numpy()
        out.append({
            "dataset": dataset, "arm": arm, "split": split, "n": s["n"],
            "accuracy": round(s["accuracy"], 4), "macro_f1": round(s["macro_f1"], 4),
            "mean_confidence": round(float(g["confidence"].mean()), 4),
            "ece": round(ece(g["confidence"], correct), 4),
            "per_class_recall": {k: round(v, 4) for k, v in s["per_class_recall"].items()},
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    for name, path in SOURCES.items():
        rows += rows_for(name, path)
        hashes[name] = {"file": str(path.relative_to(ROOT)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / "baseline.json").write_text(json.dumps({"sources": hashes, "rows": rows}, indent=1))
    lines = ["| dataset | arm | split | n | accuracy | macro-F1 | mean conf | ECE |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['split']} | {r['n']} | {r['accuracy']:.3f} | "
                     f"{r['macro_f1']:.3f} | {r['mean_confidence']:.3f} | {r['ece']:.3f} |")
    (OUT / "baseline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
