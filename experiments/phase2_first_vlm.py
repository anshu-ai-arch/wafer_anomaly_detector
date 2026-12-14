"""Phase 2: first open-source VLM on WM-811K wafer maps.

Arms (same images, same model, same answer format):
  V0  class names only
  V1  class names + Defect Cards (written definitions)
The class is read from the next-token probabilities of the answer letters, so
every prediction has a logit-based confidence. Option order is shuffled per
image to cancel position bias. Also generates JSON explanations for a small
sample to check the output format.

Writes: predictions.csv, explanations.jsonl, prompt_example.txt, results.json, results.md.
Model weights and raw data stay on the Kaggle machine."""
import json, re, sys, threading, time, queue
import numpy as np
import pandas as pd
import torch

from specagent import cards as cardlib
from specagent.data import wm811k
from specagent.eval.metrics import ece, summarize
from specagent.vlm import LETTERS, VLM

SMOKE = "--smoke" in sys.argv
MODEL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "Qwen/Qwen3.5-4B")
PACK = cardlib.load("wm811k")
CARDS = {c["class"]: c for c in PACK["cards"]}
SYSTEM = "You are a semiconductor yield engineer who classifies wafer bin maps into failure pattern classes."
LEGEND = PACK["image_legend"]


def options_block(order, arm):
    out = []
    for letter, cls in zip(LETTERS, order):
        out.append(f"{letter}. {cls}" + (": " + cardlib.card_text(CARDS[cls]) if arm == "V1" else ""))
    return ("\n\n" if arm == "V1" else "\n").join(out)


def choose_parts(img, order, arm):
    head = "Class definitions:\n\n" if arm == "V1" else "Classes:\n"
    return [img, f"{LEGEND}\n\n{head}{options_block(order, arm)}\n\n"
                 "Which class does this wafer map belong to? Answer with the letter only."]


def explain_parts(img):
    defs = "\n\n".join(f"{c}: {cardlib.card_text(CARDS[c])}" for c in wm811k.CLASSES)
    return [img, f"{LEGEND}\n\nClass definitions:\n\n{defs}\n\n"
                 "Classify this wafer map. Reply with one JSON object and nothing else, with these keys:\n"
                 '"observations": what you see in the image, one sentence\n'
                 '"predicted_class": one of ' + json.dumps(wm811k.CLASSES) + "\n"
                 '"explanation": which criteria of the chosen class are met and why the closest other class was rejected, at most two sentences']


def order_for(row, n=len(wm811k.CLASSES)):
    return [wm811k.CLASSES[i] for i in np.random.default_rng(int(row)).permutation(n)]


def run_jobs(models, jobs, fn):
    """Run fn(model, job) over all jobs, one worker thread per GPU."""
    q, out, errs = queue.Queue(), [], []
    for j in jobs:
        q.put(j)

    def work(m):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                out.append(fn(m, j))
            except Exception as e:  # keep the first error, stop the run
                errs.append(e)
                return
            if len(out) % 200 == 0:
                print(f"  {len(out)}/{len(jobs)}", flush=True)

    ts = [threading.Thread(target=work, args=(m,)) for m in models]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        raise errs[0]
    return out


def main():
    df = wm811k.load_split()
    use = df[df["split"].isin(["calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(2).reset_index(drop=True)
    images = {r: wm811k.render(m) for r, m in zip(use["row"], use["waferMap"])}
    print(f"{len(use)} images; model {MODEL}", flush=True)

    t = time.time()
    models = [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    for m in models:  # torch.linalg initialises lazily and not thread-safely: touch it here, before the worker threads start
        torch.linalg.solve_triangular(torch.eye(2, device=m.device), torch.ones(2, 1, device=m.device), upper=False)
        m.choose(SYSTEM, ["warm-up. Answer A."], 2)
    print(f"loaded {len(models)} model copies in {time.time() - t:.0f}s", flush=True)

    r0 = int(use["row"][0])
    example = {arm: models[0].prompt_text(SYSTEM, choose_parts(images[r0], order_for(r0), arm)) for arm in ("V0", "V1")}
    open("prompt_example.txt", "w").write("\n\n=========\n\n".join(f"[{a}]\n{re.sub(r'(<\|image_pad\|>)+', '<IMAGE>', p)}" for a, p in example.items()))
    print(example["V0"][-400:], flush=True)

    def classify(m, job):
        row, label, split, arm = job
        order = order_for(row)
        p, mass = m.choose(SYSTEM, choose_parts(images[row], order, arm), len(order))
        probs = {c: float(x) for c, x in zip(order, p)}
        pred = max(probs, key=probs.get)
        return {"row": row, "split": split, "label": label, "arm": arm, "pred": pred, "confidence": probs[pred],
                "letter_mass": mass, "probs": json.dumps({c: round(probs[c], 4) for c in wm811k.CLASSES})}

    t = time.time()
    jobs = [(int(r), l, s, arm) for arm in ("V0", "V1") for r, l, s in zip(use["row"], use["label"], use["split"])]
    preds = pd.DataFrame(run_jobs(models, jobs, classify)).sort_values(["arm", "split", "row"])
    secs = (time.time() - t) / len(jobs) * len(models)
    preds.to_csv("predictions.csv", index=False)
    print(f"classified {len(jobs)} in {time.time() - t:.0f}s ({secs:.2f}s per image per GPU)", flush=True)

    results = {"smoke": SMOKE, "model": MODEL, "n_gpus": len(models), "seconds_per_image_per_gpu": round(secs, 3),
               "cards_version": PACK["version"], "arms": {}}
    for arm in ("V0", "V1"):
        for split in ("calib", "test"):
            d = preds[(preds["arm"] == arm) & (preds["split"] == split)]
            s = summarize(d["label"].values, d["pred"].values, wm811k.CLASSES)
            ok = (d["label"] == d["pred"]).values
            s.update(mean_confidence=float(d["confidence"].mean()), ece=ece(d["confidence"].values, ok),
                     mean_letter_mass=float(d["letter_mass"].mean()),
                     pred_counts=d["pred"].value_counts().to_dict())
            results["arms"][f"{arm}_{split}"] = s
            print(f"[{arm} {split}] acc {s['accuracy']:.3f} macro-F1 {s['macro_f1']:.3f} ECE {s['ece']:.3f}", flush=True)

    # explanations on a small calib sample, V1 context
    t = time.time()
    samp = use[use["split"] == "calib"].groupby("label").head(1 if SMOKE else 3)

    def explain(m, job):
        row, label = job
        raw = m.generate(SYSTEM, explain_parts(images[row]), max_new_tokens=220)
        try:
            js = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            valid = isinstance(js, dict) and js.get("predicted_class") in wm811k.CLASSES and "explanation" in js
        except Exception:
            js, valid = None, False
        return {"row": row, "label": label, "valid_json": valid, "output": js, "raw": raw}

    ex = run_jobs(models, [(int(r), l) for r, l in zip(samp["row"], samp["label"])], explain)
    with open("explanations.jsonl", "w") as f:
        for e in sorted(ex, key=lambda e: e["row"]):
            f.write(json.dumps(e) + "\n")
    results["explanations"] = {"n": len(ex), "valid_json_rate": float(np.mean([e["valid_json"] for e in ex])),
                               "accuracy": float(np.mean([e["valid_json"] and e["output"]["predicted_class"] == e["label"] for e in ex])),
                               "seconds_each_per_gpu": round((time.time() - t) / len(ex) * len(models), 1)}
    print("explanations", results["explanations"], flush=True)
    print(ex[0]["raw"][:500], flush=True)

    json.dump(results, open("results.json", "w"), indent=1, default=str)
    lines = ["| Arm | Split | n | Accuracy | Macro-F1 | Mean confidence | ECE |", "|---|---|---|---|---|---|---|"]
    for k, s in results["arms"].items():
        arm, split = k.split("_")
        lines.append(f"| {arm} | {split} | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['mean_confidence']:.3f} | {s['ece']:.3f} |")
    open("results.md", "w").write(f"Model {MODEL}. V0 = class names only, V1 = class names + Defect Cards.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
