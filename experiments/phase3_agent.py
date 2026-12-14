"""Phase 3: the full labeler on WM-811K with a small example set.

The "customer" gives the Defect Cards plus K example images per class
(default 5, i.e. 45 labeled images in total). Arms, all on the same images:
  D   DINOv2 nearest example only (no VLM), same 45 examples
  E   VLM: class names + one example image per class (no definitions)
  V2  VLM: Defect Cards + one example image per class
  V4  shortlist of 3 classes from D, then VLM with cards + examples (full agent)
The example shown for a class is the reference example most similar to the query.
Then the full output record (class, confidence, explanation, criteria check,
review flag) is produced for a sample of test images.

Writes: predictions.csv, outputs.jsonl, prompt_example.txt, results.json, results.md."""
import json, re, sys, time
import numpy as np
import pandas as pd
import torch

from specagent import agent, cards as cardlib
from specagent.data import wm811k
from specagent.embed import Embedder
from specagent.eval.metrics import ece, summarize
from specagent.parallel import run_jobs, warm_up
from specagent.vlm import VLM

SMOKE = "--smoke" in sys.argv
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
MODEL, K, SHORT = arg("model", "Qwen/Qwen3.5-4B"), int(arg("shots", 5)), int(arg("shortlist", 3))
ARMS = arg("arms", "E,V2,V4").split(",")
PACK = cardlib.load("wm811k")
CLASSES = wm811k.CLASSES
SYSTEM = "You are a semiconductor yield engineer who classifies wafer bin maps into failure pattern classes."


def main():
    df = wm811k.load_split()
    rng = np.random.default_rng(0)
    ref = df[df["split"] == "ref"]
    ref = pd.concat([g.iloc[rng.permutation(len(g))[:K]] for _, g in ref.groupby("label")]).reset_index(drop=True)
    use = df[df["split"].isin(["calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(2).reset_index(drop=True)
    images = {int(r): wm811k.render(m) for r, m in zip(use["row"], use["waferMap"])}
    ref_images = [wm811k.render(m) for m in ref["waferMap"]]
    print(f"{len(use)} images, {len(ref)} reference examples ({K} per class); model {MODEL}", flush=True)

    enc = Embedder("facebook/dinov2-base")
    refs = agent.References(ref_images, ref["label"].values, enc.images(ref_images), CLASSES)
    X = dict(zip(images, enc.images(list(images.values()))))
    del enc
    torch.cuda.empty_cache()

    t = time.time()
    models = [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    warm_up(models, SYSTEM)
    print(f"loaded {len(models)} model copies in {time.time() - t:.0f}s", flush=True)

    def build(row, arm):
        """(option order, user-turn parts, DINO class scores) for one image and arm."""
        short, scores = refs.shortlist(X[row], SHORT if arm == "V4" else len(CLASSES))
        prm = np.random.default_rng(row).permutation(len(short))
        order = [short[i] for i in prm]
        ex = {c: refs.images[scores[c][1]] for c in order}
        return order, agent.decide_parts(images[row], order, PACK, with_cards=arm != "E", examples=ex), scores

    r0 = int(use["row"][0])
    with open("prompt_example.txt", "w") as f:
        for arm in ARMS:
            p = models[0].prompt_text(SYSTEM, build(r0, arm)[1])
            f.write(f"[{arm}]\n" + re.sub(r"(<\|image_pad\|>)+", "<IMAGE>", p) + "\n\n=========\n\n")

    def classify(m, job):
        row, label, split, arm = job
        order, parts, scores = build(row, arm)
        p, mass = m.choose(SYSTEM, parts, len(order))
        probs = {c: 0.0 for c in CLASSES} | {c: float(x) for c, x in zip(order, p)}
        pred = max(probs, key=probs.get)
        return {"row": row, "split": split, "label": label, "arm": arm, "pred": pred, "confidence": probs[pred],
                "letter_mass": mass, "probs": json.dumps({c: round(probs[c], 4) for c in CLASSES})}

    rows = list(zip(use["row"].astype(int), use["label"], use["split"]))
    recs = []
    for r, l, s in rows:  # arm D: nearest reference example
        sc = {c: v[0] for c, v in refs.class_scores(X[r]).items()}
        z = np.array([sc[c] for c in CLASSES]) / 0.05
        p = np.exp(z - z.max()); p /= p.sum()
        top3 = sorted(CLASSES, key=lambda c: -sc[c])[:SHORT]
        recs.append({"row": r, "split": s, "label": l, "arm": "D", "pred": CLASSES[int(p.argmax())], "confidence": float(p.max()),
                     "letter_mass": 1.0, "probs": json.dumps(dict(zip(CLASSES, p.round(4).tolist()))), "in_shortlist": l in top3})
    timing = {}
    for arm in ARMS:
        t = time.time()
        recs += run_jobs(models, [(r, l, s, arm) for r, l, s in rows], classify)
        timing[arm] = round((time.time() - t) / len(rows) * len(models), 2)
        print(f"[{arm}] done, {timing[arm]}s per image per GPU", flush=True)
        pd.DataFrame(recs).to_csv("predictions.csv", index=False)
    preds = pd.DataFrame(recs)

    results = {"smoke": SMOKE, "model": MODEL, "shots_per_class": K, "shortlist": SHORT, "cards_version": PACK["version"],
               "seconds_per_image_per_gpu": timing, "reference_rows": ref["row"].astype(int).tolist(), "arms": {}}
    for arm in ["D"] + ARMS:
        for split in ("calib", "test"):
            d = preds[(preds["arm"] == arm) & (preds["split"] == split)]
            s = summarize(d["label"].values, d["pred"].values, CLASSES)
            s.update(mean_confidence=float(d["confidence"].mean()), ece=ece(d["confidence"].values, (d["label"] == d["pred"]).values))
            if arm == "D":
                s["shortlist_recall"] = float(d["in_shortlist"].mean())
            results["arms"][f"{arm}_{split}"] = s
            print(f"[{arm} {split}] acc {s['accuracy']:.3f} macro-F1 {s['macro_f1']:.3f} ECE {s['ece']:.3f}", flush=True)

    # full output records for a sample of test images, using the last arm's decision
    final = ARMS[-1]
    d = preds[(preds["arm"] == final) & (preds["split"] == "test")]
    samp = d.groupby("label").head(1 if SMOKE else 10)

    def explain(m, job):
        row, label, probs = job
        ranked = sorted(probs, key=probs.get, reverse=True)
        raw = m.generate(SYSTEM, agent.explain_parts(images[row], ranked[0], PACK, ranked[1]), max_new_tokens=260)
        rec = agent.output_record(f"wm811k_row_{row}", probs, agent.parse_json(raw), review_threshold=0.5)
        rec["true_class"] = label
        return rec

    t = time.time()
    out = run_jobs(models, [(int(r), l, json.loads(p)) for r, l, p in zip(samp["row"], samp["label"], samp["probs"])], explain, every=30)
    with open("outputs.jsonl", "w") as f:
        for o in sorted(out, key=lambda o: o["image_id"]):
            f.write(json.dumps(o) + "\n")
    ok = np.array([o["predicted_classes"][0] == o["true_class"] for o in out])
    flag = np.array([bool(o["criteria_check"]) and any(str(c.get("met")).lower() == "no" for c in o["criteria_check"] if isinstance(c, dict)) for o in out])
    results["explanations"] = {"n": len(out), "arm": final, "valid_json_rate": float(np.mean([o["explanation"] is not None for o in out])),
                               "criteria_fail_rate_when_wrong": float(flag[~ok].mean()) if (~ok).any() else None,
                               "criteria_fail_rate_when_right": float(flag[ok].mean()) if ok.any() else None,
                               "seconds_each_per_gpu": round((time.time() - t) / len(out) * len(models), 1)}
    print("explanations", results["explanations"], flush=True)
    print(json.dumps(out[0])[:700], flush=True)

    json.dump(results, open("results.json", "w"), indent=1, default=str)
    lines = ["| Arm | Split | n | Accuracy | Macro-F1 | Mean confidence | ECE |", "|---|---|---|---|---|---|---|"]
    for k, s in results["arms"].items():
        a, sp = k.split("_")
        lines.append(f"| {a} | {sp} | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['mean_confidence']:.3f} | {s['ece']:.3f} |")
    open("results.md", "w").write(f"Model {MODEL}, {K} example images per class.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
