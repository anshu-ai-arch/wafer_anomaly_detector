"""Part 2: fit the calibration layer on calib, measure on test (CPU only, saved predictions).

For every VLM arm compares: raw | temperature only | letter debias + temperature.
The option order of each image is re-created from the saved DINOv2 (arm D)
probabilities; images whose order cannot be recovered exactly (tied, rounded
DINOv2 probabilities) are counted and left out of the debiasing fit.

    PYTHONPATH=. python experiments/part2_calibration.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specagent.calibrate import Calibrator, option_order
from specagent.eval.confidence import summary, threshold_for_accuracy

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"carinthia_s": ROOT / "results/sem_agent/predictions.csv",
           "wm811k": ROOT / "results/wm_agent_r4/predictions.csv"}
SHORTLIST = {"V4": 3}          # arms that showed only the top-k DINOv2 classes
OUT = ROOT / "results/part2_calibration"


def load(path):
    df = pd.read_csv(path)
    classes = list(json.loads(df["probs"].iloc[0]))
    df["P"] = df["probs"].map(lambda s: np.array([json.loads(s)[c] for c in classes]))
    return df, classes


def orders_for(df_arm, d_probs, classes, k):
    orders, exact = [], []
    for i in df_arm["id"]:
        p = d_probs[i]
        ranked = sorted(classes, key=lambda c: -p[classes.index(c)])
        top = sorted(p, reverse=True)[:k + 1]
        exact.append(len(set(top)) == len(top))           # no ties among shown (+ next) classes
        orders.append(option_order(i, ranked[:k]))
    return orders, np.array(exact)


def evaluate(P, y, target_conf_thr=None):
    s = summary(P, y)
    if target_conf_thr is not None:
        conf, ok = P.max(1), P.argmax(1) == y
        auto = conf >= target_conf_thr
        s["auto_share_at_calib_thr95"] = float(auto.mean())
        s["auto_accuracy_at_calib_thr95"] = float(ok[auto].mean()) if auto.any() else None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report, params = [], {}
    for name, path in SOURCES.items():
        df, C = load(path)
        d_probs = dict(zip(df[df.arm == "D"]["id"], df[df.arm == "D"]["P"]))
        for arm in sorted(df.arm.unique()):
            if arm == "D" or arm == "E":
                continue
            k = SHORTLIST.get(arm, len(C))
            sub = {s: df[(df.arm == arm) & (df.split == s)] for s in ("calib", "test")}
            data = {}
            for s, g in sub.items():
                orders, exact = orders_for(g, d_probs, C, k)
                data[s] = (np.stack(g["P"].to_list()), g["label"].map(C.index).to_numpy(), orders, exact)
            Pc, yc, oc, ec = data["calib"]
            Pt, yt, ot, et = data["test"]
            variants = {
                "raw": Calibrator(),
                "temperature": Calibrator().fit(Pc, yc),
                "debias+temperature": Calibrator().fit(Pc[ec], yc[ec], [o for o, e in zip(oc, ec) if e], C),
            }
            for vname, cal in variants.items():
                use_orders = vname == "debias+temperature"
                Qc = cal.transform(Pc, oc if use_orders else None, C) if vname != "raw" else Pc
                Qt = cal.transform(Pt, ot if use_orders else None, C) if vname != "raw" else Pt
                thr = threshold_for_accuracy(Qc.max(1), Qc.argmax(1) == yc, 0.95)
                row = {"dataset": name, "arm": arm, "variant": vname, **cal.to_dict(),
                       "order_recovered_calib": round(float(ec.mean()), 3),
                       "calib_thr95": None if thr is None else round(thr, 4),
                       **{f"test_{k2}": v for k2, v in evaluate(Qt, yt, thr).items()}}
                report.append(row)
                params[f"{name}/{arm}/{vname}"] = cal.to_dict()
    (OUT / "results.json").write_text(json.dumps({"rows": report, "params": params}, indent=1))
    cols = ["dataset", "arm", "variant", "temperature", "letter_prior", "test_accuracy", "test_ece",
            "test_mean_confidence", "calib_thr95", "test_auto_share_at_calib_thr95", "test_auto_accuracy_at_calib_thr95"]
    t = pd.DataFrame(report)[cols]
    (OUT / "results.md").write_text(t.to_markdown(index=False) + "\n")
    print(t.to_string(index=False))
    print("order recovered (calib):", {f"{r['dataset']}/{r['arm']}": r["order_recovered_calib"] for r in report if r["variant"] == "raw"})


if __name__ == "__main__":
    main()
