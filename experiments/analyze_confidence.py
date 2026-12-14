"""Phase 4 (runs locally on saved predictions, no GPU): calibration, human-review
routing and the hybrid of VLM and DINO for one results folder.

    python experiments/analyze_confidence.py results/sem_agent

Everything is fitted on the calib split and reported on the test split."""
import json, pathlib, sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from specagent.eval import confidence as cf
from specagent.eval.metrics import summarize


def load(folder):
    p = pd.read_csv(folder / "predictions.csv")
    key = "id" if "id" in p else "row"
    classes = list(json.loads(p["probs"].iloc[0]))
    out = {}
    for arm, d in p.groupby("arm"):
        d = d.sort_values(key)
        P = np.array([[json.loads(s)[c] for c in classes] for s in d["probs"]])
        out[arm] = {"P": P, "y": np.array([classes.index(l) for l in d["label"]]), "split": d["split"].values, "key": d[key].values}
    return out, classes


def evaluate(P, y, split, classes, targets=(0.90, 0.95)):
    c, t = split == "calib", split == "test"
    T = cf.fit_temperature(P[c], y[c])
    Q = cf.scale(P, T)
    raw, cal = cf.summary(P[t], y[t]), cf.summary(Q[t], y[t])
    s = summarize(np.array(classes)[y[t]], np.array(classes)[Q[t].argmax(1)], classes)
    r = {"n_test": int(t.sum()), "accuracy": raw["accuracy"], "macro_f1": s["macro_f1"], "temperature": round(T, 3),
         "ece_raw": round(raw["ece"], 4), "ece_calibrated": round(cal["ece"], 4), "routing": {}}
    conf, ok = Q.max(1), Q.argmax(1) == y
    for g in targets:  # threshold chosen on calib, applied unchanged to test
        th = cf.threshold_for_accuracy(conf[c], ok[c], g)
        if th is None:
            r["routing"][str(g)] = {"threshold": None, "auto_labeled": 0.0, "accuracy_of_auto_labels": None}
        else:
            keep = t & (conf >= th)
            r["routing"][str(g)] = {"threshold": round(th, 4), "auto_labeled": round(float(keep.sum() / t.sum()), 4),
                                    "accuracy_of_auto_labels": round(float(ok[keep].mean()), 4) if keep.any() else None}
    return r, Q


def main(folder):
    folder = pathlib.Path(folder)
    arms, classes = load(folder)
    res, Qs = {}, {}
    for arm, a in arms.items():
        res[arm], Qs[arm] = evaluate(a["P"], a["y"], a["split"], classes)
    if "D" in arms:
        vlm = [a for a in arms if a != "D"]
        cal_acc = lambda a: (Qs[a].argmax(1) == arms[a]["y"])[arms[a]["split"] == "calib"].mean()
        best = max(vlm, key=cal_acc)
        y, split = arms[best]["y"], arms[best]["split"]
        assert (arms[best]["key"] == arms["D"]["key"]).all()
        c = split == "calib"
        ws = np.linspace(0, 1, 21)
        w = float(ws[int(np.argmax([(cf.hybrid(Qs[best][c], Qs["D"][c], w).argmax(1) == y[c]).mean() for w in ws]))])
        res[f"H({best}+D)"], _ = evaluate(cf.hybrid(Qs[best], Qs["D"], w), y, split, classes)
        res[f"H({best}+D)"]["vlm_weight"] = w
    json.dump(res, open(folder / "confidence.json", "w"), indent=1)
    lines = ["| Arm | Accuracy | Macro-F1 | ECE raw | ECE calibrated | Auto-labeled at 90% target (accuracy) | Auto-labeled at 95% target (accuracy) |",
             "|---|---|---|---|---|---|---|"]
    f = lambda x: "none" if x["threshold"] is None else f"{x['auto_labeled']:.0%} ({x['accuracy_of_auto_labels']:.3f})" if x["accuracy_of_auto_labels"] is not None else "0%"
    for arm, r in res.items():
        lines.append(f"| {arm} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['ece_raw']:.3f} | {r['ece_calibrated']:.3f} | {f(r['routing']['0.9'])} | {f(r['routing']['0.95'])} |")
    text = ("Test split. Temperature and review thresholds are fitted on the calib split only.\n"
            "'Auto-labeled' = share of test images whose calibrated confidence is above the threshold; the rest go to human review.\n\n" + "\n".join(lines) + "\n")
    open(folder / "confidence.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
