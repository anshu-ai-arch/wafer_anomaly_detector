"""Phase 4b: multi-label labeling on MixedWM38 (several patterns on one wafer).

The labeler asks one yes/no question per class: "does this wafer show pattern X?"
  M0  class name only            M1  class name + Defect Card criteria
P(yes) per class is the confidence. A class is predicted when P(yes) >= threshold
(0.5, and a per-class threshold tuned on calib).
Baselines on the same test images: DINOv2 + one-vs-rest logistic regression
trained on 40 and on 300 labeled wafers.
Writes predictions.csv, outputs.jsonl, results.json, results.md."""
import json, sys, time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from specagent import cards as cardlib
from specagent.data import mixedwm38 as mw, wm811k
from specagent.embed import Embedder
from specagent.parallel import run_jobs, warm_up
from specagent.vlm import VLM

SMOKE = "--smoke" in sys.argv
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
MODEL = arg("model", "Qwen/Qwen3.5-4B")
PACK = cardlib.load("wm811k")
CARDS = {c["class"]: c for c in PACK["cards"]}
C = mw.CLASSES
SYSTEM = "You are a semiconductor yield engineer who checks wafer bin maps for failure patterns."
LEGEND = wm811k.LEGENDS["red_on_grey"] + " Isolated single failing dies have been removed so that only grouped failures are shown."
# Random is judged on the picture with all failing dies, because removing isolated dies removes the pattern itself
LEGEND_ALL = wm811k.LEGENDS["red_on_grey"]


def picture(m, cls):
    return wm811k.render(m if cls == "Random" else wm811k.denoise(m), style="red_on_grey", smooth=True)


def question(m, cls, arm, yes_first):
    card = CARDS[cls]
    body = f'Pattern "{cls}"'
    if arm == "M1":
        body += f": {card['summary']}\n" + "\n".join("  - " + c for c in card["criteria"])
    opts = "A. yes\nB. no" if yes_first else "A. no\nB. yes"
    return [picture(m, cls), f"{LEGEND_ALL if cls == 'Random' else LEGEND}\n\nA wafer can show several failure patterns at the same time.\n\n{body}\n\n"
                             f"Is this pattern present on this wafer (possibly together with other patterns)?\n{opts}\nAnswer with the letter only."]


def scores(Y, P, th):
    pred = (P >= th).astype(int)
    return {"micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
            "exact_match": float((pred == Y).all(1).mean()),
            "per_class_f1": dict(zip(C, f1_score(Y, pred, average=None, zero_division=0).round(3).tolist()))}


def tune(Y, P):
    grid = np.linspace(0.05, 0.95, 19)
    return np.array([grid[int(np.argmax([f1_score(Y[:, j], P[:, j] >= t, zero_division=0) for t in grid]))] for j in range(Y.shape[1])])


def main():
    maps, Y = mw.load()
    sp = mw.sample_split(Y, *((40, 16, 16) if SMOKE else (300, 300, 600)))
    print({k: len(v) for k, v in sp.items()}, "label frequency in test:", dict(zip(C, Y[sp["test"]].mean(0).round(2).tolist())), flush=True)

    enc = Embedder("facebook/dinov2-base")
    emb = {s: enc.images(wm811k.render(maps[i]) for i in idx) for s, idx in sp.items()}
    del enc
    torch.cuda.empty_cache()
    results = {"smoke": SMOKE, "model": MODEL, "n": {k: len(v) for k, v in sp.items()}, "arms": {}}
    P_all = {}
    for n in (40, 300):
        Pc, Pt = np.zeros((len(sp["calib"]), len(C))), np.zeros((len(sp["test"]), len(C)))
        # the n training wafers must cover every pattern-count group: take every k-th reference wafer, not a prefix
        sel = np.linspace(0, len(sp["ref"]) - 1, min(n, len(sp["ref"]))).astype(int)
        xtr, ytr = emb["ref"][sel], Y[sp["ref"]][sel]
        for j in range(len(C)):
            if ytr[:, j].min() == ytr[:, j].max():
                Pc[:, j] = Pt[:, j] = ytr[:, j].mean()
                continue
            clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(xtr, ytr[:, j])
            Pc[:, j], Pt[:, j] = clf.predict_proba(emb["calib"])[:, 1], clf.predict_proba(emb["test"])[:, 1]
        P_all[f"B{n}"] = (Pc, Pt)

    models = [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    warm_up(models, SYSTEM)

    def ask(m, job):
        split, k, i, j, arm = job
        yes_first = bool(np.random.default_rng(i * 31 + j).integers(2))
        p, _ = m.choose(SYSTEM, question(maps[i], C[j], arm, yes_first), 2)
        return split, k, j, float(p[0] if yes_first else p[1])

    timing = {}
    for arm in ("M0", "M1"):
        t = time.time()
        jobs = [(s, k, int(i), j, arm) for s in ("calib", "test") for k, i in enumerate(sp[s]) for j in range(len(C))]
        P = {"calib": np.zeros((len(sp["calib"]), len(C))), "test": np.zeros((len(sp["test"]), len(C)))}
        for s, k, j, p in run_jobs(models, jobs, ask, every=1000):
            P[s][k, j] = p
        timing[arm] = round((time.time() - t) / (len(jobs) / len(C)) * len(models), 2)
        P_all[arm] = (P["calib"], P["test"])
        print(f"[{arm}] {timing[arm]}s per image per GPU (8 questions)", flush=True)

    Yc, Yt = Y[sp["calib"]], Y[sp["test"]]
    rows = []
    for arm, (Pc, Pt) in P_all.items():
        th = tune(Yc, Pc)
        results["arms"][arm] = {"threshold_0.5": scores(Yt, Pt, 0.5), "threshold_tuned_on_calib": scores(Yt, Pt, th), "thresholds": dict(zip(C, th.round(2).tolist()))}
        n_pat = Yt.sum(1)
        results["arms"][arm]["exact_match_by_pattern_count"] = {str(g): float((((Pt >= th) == Yt).all(1))[np.minimum(n_pat, 3) == g].mean()) for g in range(4)}
        for k, i in enumerate(sp["test"]):
            rows.append({"index": int(i), "arm": arm, "true": json.dumps([c for c, y in zip(C, Yt[k]) if y]),
                         "probs": json.dumps(dict(zip(C, Pt[k].round(4).tolist()))),
                         "pred": json.dumps([c for c, p, t_ in zip(C, Pt[k], th) if p >= t_])})
        print(arm, json.dumps(results["arms"][arm]["threshold_tuned_on_calib"]), flush=True)
    results["seconds_per_image_per_gpu"] = timing
    pd.DataFrame(rows).to_csv("predictions.csv", index=False)
    json.dump(results, open("results.json", "w"), indent=1)

    # multi-label output records in the brief's format (M1)
    Pt, th = P_all["M1"][1], tune(Yc, P_all["M1"][0])
    with open("outputs.jsonl", "w") as f:
        for k, i in enumerate(sp["test"][:50]):
            pred = [c for c, p, t_ in zip(C, Pt[k], th) if p >= t_]
            f.write(json.dumps({"image_id": f"mixedwm38:{int(i)}", "predicted_classes": pred or ["none"],
                                "class_confidence": {c: round(float(p), 4) for c, p in zip(C, Pt[k])},
                                "confidence": round(float(np.prod(np.where(Pt[k] >= th, Pt[k], 1 - Pt[k]))), 4),
                                "true_classes": [c for c, y in zip(C, Yt[k]) if y] or ["none"]}) + "\n")

    lines = ["| Arm | Threshold | Micro-F1 | Macro-F1 | Exact match |", "|---|---|---|---|---|"]
    for arm, r in results["arms"].items():
        for name, key in (("0.5", "threshold_0.5"), ("tuned on calib", "threshold_tuned_on_calib")):
            s = r[key]
            lines.append(f"| {arm} | {name} | {s['micro_f1']:.3f} | {s['macro_f1']:.3f} | {s['exact_match']:.3f} |")
    open("results.md", "w").write(f"MixedWM38 multi-label, {len(sp['test'])} test wafers, model {MODEL}. "
                                  "M0 = yes/no per class with class name, M1 = with Defect Card criteria, "
                                  "B40 / B300 = DINOv2 + logistic regression on 40 / 300 labeled wafers.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
