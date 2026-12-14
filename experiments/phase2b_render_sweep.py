"""Phase 2b: which picture of a wafer map can the VLM read best?

Same model, same Defect Cards, same calib images; only the rendering changes.
Uses the calib split only, so the choice does not touch the test set.
  R0 blue/yellow grid (Phase 2)        R1 red on grey
  R2 white on dark                     R3 red on grey, smoothed
  R4 red on grey, isolated failures removed + smoothed
  R5 two pictures: R3 and R4 side by side as separate images
Also a 'describe first' variant on the best-looking render (R3): the model
writes one sentence about what it sees, then decides.
Writes predictions.csv, results.json, results.md."""
import json, sys, time
import numpy as np
import pandas as pd
import torch

from specagent import cards as cardlib
from specagent.data import wm811k
from specagent.eval.metrics import ece, summarize
from specagent.parallel import run_jobs, warm_up
from specagent.vlm import LETTERS, VLM

SMOKE = "--smoke" in sys.argv
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
MODEL, PER_CLASS = arg("model", "Qwen/Qwen3.5-4B"), int(arg("per-class", 30))
PACK = cardlib.load("wm811k")
CARDS = {c["class"]: c for c in PACK["cards"]}
CLASSES = wm811k.CLASSES
SYSTEM = "You are a semiconductor yield engineer who classifies wafer bin maps into failure pattern classes."
L = wm811k.LEGENDS
RENDERS = {
    "R0": (lambda m: [wm811k.render(m)], L["blue_yellow"]),
    "R1": (lambda m: [wm811k.render(m, style="red_on_grey")], L["red_on_grey"]),
    "R2": (lambda m: [wm811k.render(m, style="white_on_dark")], L["white_on_dark"]),
    "R3": (lambda m: [wm811k.render(m, style="red_on_grey", smooth=True)], L["red_on_grey"]),
    "R4": (lambda m: [wm811k.render(wm811k.denoise(m), style="red_on_grey", smooth=True)],
           L["red_on_grey"] + " Isolated single failing dies have been removed so that only grouped failures are shown."),
    "R5": (lambda m: [wm811k.render(m, style="red_on_grey", smooth=True), wm811k.render(wm811k.denoise(m), style="red_on_grey", smooth=True)],
           L["red_on_grey"] + " The first picture shows all failing dies. The second picture shows the same wafer with isolated single failing dies removed, so only grouped failures remain."),
}


def parts_for(wafer, order, arm, note=None):
    fn, legend = RENDERS[arm]
    defs = "\n\n".join(f"{l}. {c}: {cardlib.card_text(CARDS[c])}" for l, c in zip(LETTERS, order))
    obs = f"\n\nWhat an inspector noted about this wafer: {note}" if note else ""
    return fn(wafer) + [f"{legend}\n\nClass definitions:\n\n{defs}{obs}\n\nWhich class does this wafer map belong to? Answer with the letter only."]


def main():
    df = wm811k.load_split()
    use = df[df["split"] == "calib"].groupby("label").head(2 if SMOKE else PER_CLASS).reset_index(drop=True)
    wafers = dict(zip(use["row"].astype(int), use["waferMap"]))
    print(f"{len(use)} calib images; model {MODEL}", flush=True)
    models = [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    warm_up(models, SYSTEM)

    def classify(m, job):
        row, label, arm = job
        order = [CLASSES[i] for i in np.random.default_rng(row).permutation(len(CLASSES))]
        note = None
        if arm == "R3+describe":
            fn, legend = RENDERS["R3"]
            note = m.generate(SYSTEM, fn(wafers[row]) + [legend + " Describe in one sentence where the failing dies are and what shape they form "
                                                         "(blob, ring, line, scattered, everywhere), and whether they touch the wafer edge or cover the center."], 70)
        p, _ = m.choose(SYSTEM, parts_for(wafers[row], order, arm.split("+")[0], note), len(order))
        probs = dict(zip(order, map(float, p)))
        pred = max(probs, key=probs.get)
        return {"row": row, "label": label, "arm": arm, "pred": pred, "confidence": probs[pred], "note": note,
                "probs": json.dumps({c: round(probs[c], 4) for c in CLASSES})}

    recs, results = [], {"smoke": SMOKE, "model": MODEL, "split": "calib", "n": len(use), "arms": {}}
    for arm in list(RENDERS) + ["R3+describe"]:
        t = time.time()
        out = run_jobs(models, [(int(r), l, arm) for r, l in zip(use["row"], use["label"])], classify)
        recs += out
        d = pd.DataFrame(out)
        s = summarize(d["label"].values, d["pred"].values, CLASSES)
        s.update(ece=ece(d["confidence"].values, (d["label"] == d["pred"]).values),
                 seconds_per_image_per_gpu=round((time.time() - t) / len(out) * len(models), 2))
        results["arms"][arm] = s
        print(f"[{arm}] acc {s['accuracy']:.3f} macro-F1 {s['macro_f1']:.3f} "
              + json.dumps({c: round(v, 2) for c, v in s["per_class_recall"].items()}), flush=True)
        pd.DataFrame(recs).to_csv("predictions.csv", index=False)
        json.dump(results, open("results.json", "w"), indent=1, default=str)
    lines = ["| Render | Accuracy | Macro-F1 | ECE | s/image |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['ece']:.3f} | {s['seconds_per_image_per_gpu']} |" for a, s in results["arms"].items()]
    open("results.md", "w").write(f"Model {MODEL}, calib subset ({len(use)} images), Defect Cards v{PACK['version']}.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
