"""Part 3: shortlist-miss correction + conformal prediction sets (CPU only, saved predictions).

The calib split is cut in two halves (fixed seed): half A fits the corrector,
temperature and hybrid weight; half B fits the conformal threshold, so the
coverage guarantee is not spoiled by reuse. Everything is reported on test.

    PYTHONPATH=. python experiments/part3_shortlist_conformal.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specagent.calibrate import Calibrator
from specagent.conformal import ConformalSets, ShortlistCorrector, set_report
from specagent.eval.confidence import hybrid, summary

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"carinthia_s": ROOT / "results/sem_agent/predictions.csv",
           "wm811k": ROOT / "results/wm_agent_r4/predictions.csv"}
K = 3
ALPHA = 0.10
OUT = ROOT / "results/part3_shortlist_conformal"


def matrices(df, classes, arm, ids):
    g = df[df.arm == arm].set_index("id").loc[ids]
    return np.stack([np.array([json.loads(s)[c] for c in classes]) for s in g["probs"]])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sets = [], []
    for name, path in SOURCES.items():
        df = pd.read_csv(path)
        C = list(json.loads(df["probs"].iloc[0]))
        lab = df[df.arm == "D"].set_index("id")
        split = {s: lab.index[lab.split == s].to_numpy() for s in ("calib", "test")}
        rng = np.random.default_rng(0)
        cal = rng.permutation(split["calib"])
        parts = {"A": cal[: len(cal) // 2], "B": cal[len(cal) // 2:], "test": split["test"]}
        y = {k: lab.loc[ids, "label"].map(C.index).to_numpy() for k, ids in parts.items()}
        D = {k: matrices(df, C, "D", ids) for k, ids in parts.items()}
        V4 = {k: matrices(df, C, "V4", ids) for k, ids in parts.items()}
        V2 = {k: matrices(df, C, "V2", ids) for k, ids in parts.items()}
        mask = {k: (np.argsort(-D[k], 1)[:, :K][:, :, None] == np.arange(len(C))).any(1).astype(float) for k in parts}

        pipes = {}
        pipes["V4 raw"] = {k: V4[k] for k in parts}
        tV4 = Calibrator().fit(V4["A"], y["A"])
        pipes["V4 + temperature"] = {k: tV4.transform(V4[k]) for k in parts}
        corr = ShortlistCorrector().fit(V4["A"], D["A"], mask["A"], y["A"])
        SC = {k: corr.transform(V4[k], D[k], mask[k]) for k in parts}
        tSC = Calibrator().fit(SC["A"], y["A"])
        pipes["V4 + shortlist correction + T"] = {k: tSC.transform(SC[k]) for k in parts}
        tV2 = Calibrator().fit(V2["A"], y["A"])
        pipes["V2 + T"] = {k: tV2.transform(V2[k]) for k in parts}
        tD = Calibrator().fit(D["A"], y["A"])
        Dt = {k: tD.transform(D[k]) for k in parts}
        ws = np.linspace(0, 1, 21)
        w = ws[int(np.argmax([(hybrid(pipes["V2 + T"]["A"], Dt["A"], w).argmax(1) == y["A"]).mean() for w in ws]))]
        H = {k: hybrid(pipes["V2 + T"][k], Dt[k], w) for k in parts}
        tH = Calibrator().fit(H["A"], y["A"])
        pipes[f"hybrid V2+D (w={w:.2f}) + T"] = {k: tH.transform(H[k]) for k in parts}

        shortlist_recall = float(mask["test"][np.arange(len(y["test"])), y["test"]].mean())
        for pname, P in pipes.items():
            s = summary(P["test"], y["test"])
            rows.append({"dataset": name, "pipeline": pname, **{k: round(v, 4) for k, v in s.items()},
                         "shortlist_recall_test": round(shortlist_recall, 3)})
            for mondrian in (False, True):
                cs = ConformalSets(ALPHA, mondrian).fit(P["B"], y["B"])
                rep = set_report(cs.predict(P["test"]), y["test"], C)
                sets.append({"dataset": name, "pipeline": pname, "per_class_guarantee": mondrian,
                             **{k: v for k, v in rep.items() if k != "per_class_coverage"},
                             "worst_class_coverage": min(rep["per_class_coverage"].values()),
                             "per_class_coverage": rep["per_class_coverage"]})
    (OUT / "results.json").write_text(json.dumps({"alpha": ALPHA, "point": rows, "sets": sets}, indent=1))
    a = pd.DataFrame(rows)[["dataset", "pipeline", "accuracy", "ece", "mean_confidence", "coverage_at_90", "coverage_at_95"]]
    b = pd.DataFrame(sets)[["dataset", "pipeline", "per_class_guarantee", "coverage", "worst_class_coverage",
                           "mean_set_size", "singleton_share", "singleton_accuracy"]]
    (OUT / "results.md").write_text(f"## Point predictions (test)\n\n{a.to_markdown(index=False)}\n\n"
                                    f"## Conformal sets, target coverage {1 - ALPHA:.0%} (test)\n\n{b.to_markdown(index=False)}\n")
    pd.set_option("display.width", 250)
    print(a.to_string(index=False)); print(); print(b.to_string(index=False))
    print("shortlist recall (test):", {r["dataset"]: r["shortlist_recall_test"] for r in rows})


if __name__ == "__main__":
    main()
