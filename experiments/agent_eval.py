"""Labeler evaluation on any dataset adapter (specagent/datasets.py).

    --dataset=carinthia_s|wm811k   --shots=5 (example images per class)
    --arms=NAME:cards:examples:shortlist:view,...   (0/1, 0/1, 0 = all classes, view name)
Built-in arm D = DINOv2 nearest reference example (no VLM) on the same examples.
Every arm is scored on calib and test. Then full output records (class,
confidence, explanation, criteria check, review flag) are written for a sample
of test images using the last arm.

Writes: predictions.csv, outputs.jsonl, prompt_example.txt, results.json, results.md."""
import json, re, sys, time, zlib
import numpy as np
import pandas as pd
import torch

from specagent import agent, datasets
from specagent.embed import Embedder
from specagent.eval.metrics import ece, summarize
from specagent.parallel import run_jobs, warm_up
from specagent.vlm import VLM

DEFAULT_ARMS = {
    "carinthia_s": "V0:0:0:0:full,V1:1:0:0:full,E:0:1:0:full,V2:1:1:0:full,V3:1:1:0:zoom,V4:1:1:2:zoom",
    "wm811k": "V1:1:0:0:blue_yellow,V2:1:1:0:blue_yellow,V4:1:1:3:blue_yellow",
}
SMOKE = "--smoke" in sys.argv
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
DATASET, MODEL, K = arg("dataset", "carinthia_s"), arg("model", "Qwen/Qwen3.5-4B"), int(arg("shots", 5))
N_EXPLAIN = int(arg("explain", 10))
ARMS = {}
for spec in arg("arms", DEFAULT_ARMS[DATASET]).split(","):
    n, c, e, s, v, *ev = spec.split(":")  # optional 6th field: view used for the example images
    # shortlist field "3n" = top-3 shortlist plus a "None of the listed classes" option
    none = s.endswith("n")
    ARMS[n] = {"cards": c == "1", "examples": e == "1", "shortlist": int(s.rstrip("n")), "none": none,
               "view": v, "example_view": ev[0] if ev and ev[0] else v}


def main():
    ds = datasets.get(DATASET)
    C, items = ds.classes, ds.items
    rng = np.random.default_rng(0)
    ref = items[items["split"] == "ref"]
    ref = pd.concat([g.iloc[rng.permutation(len(g))[:K]] for _, g in ref.groupby("label")]).reset_index(drop=True)
    use = items[items["split"].isin(["calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(2).reset_index(drop=True)
    print(f"{DATASET}: {len(use)} images {use.groupby('split')['label'].value_counts().to_dict()}, "
          f"{len(ref)} reference examples ({K} per class); model {MODEL}; arms {ARMS}", flush=True)

    primary = lambda i: ds.view(i)[0][0]
    enc = Embedder("facebook/dinov2-base")
    ref_images = {v: [ds.view(i, v)[0][0] for i in ref["id"]] for v in {a["example_view"] for a in ARMS.values()}}
    refs = agent.References([primary(i) for i in ref["id"]], ref["label"].values, enc.images(primary(i) for i in ref["id"]), C)
    X = dict(zip(use["id"], enc.images(primary(i) for i in use["id"])))
    del enc
    torch.cuda.empty_cache()

    t = time.time()
    models = [VLM(MODEL, "auto")] if "--split-gpus" in sys.argv else [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    warm_up(models, ds.system)
    print(f"loaded {len(models)} model copies in {time.time() - t:.0f}s", flush=True)

    def build(i, arm):
        a = ARMS[arm]
        short, scores = refs.shortlist(X[i], a["shortlist"] or len(C))
        order = [short[j] for j in np.random.default_rng(zlib.crc32(str(i).encode())).permutation(len(short))]
        views, legend = ds.view(i, a["view"])
        ex = {c: ref_images[a["example_view"]][scores[c][1]] for c in order} if a["examples"] else None
        if ex and a["example_view"] == "crop":
            legend += " The example images are enlarged crops around the defect; the image to classify is the full picture."
        return order, agent.decide_parts(views, order, ds.pack, with_cards=a["cards"], examples=ex, legend=legend,
                                         none_option=a["none"])

    i0 = use["id"][0]
    with open("prompt_example.txt", "w") as f:
        for arm in ARMS:
            f.write(f"[{arm}]\n" + re.sub(r"(<\|image_pad\|>)+", "<IMAGE>", models[0].prompt_text(ds.system, build(i0, arm)[1])) + "\n\n=========\n\n")

    def classify(m, job):
        i, label, split, arm = job
        order, parts = build(i, arm)
        p, mass = m.choose(ds.system, parts, len(order) + ARMS[arm]["none"])
        probs = {c: 0.0 for c in C} | {c: float(x) for c, x in zip(order, p)}
        pred = max(probs, key=probs.get)
        # saved so the option order no longer has to be re-created from rounded DINOv2 probabilities
        return {"id": i, "split": split, "label": label, "arm": arm, "pred": pred, "confidence": probs[pred],
                "letter_mass": mass, "probs": json.dumps({c: round(probs[c], 4) for c in C}),
                "order": json.dumps(order), "p_none": round(float(p[-1]), 4) if ARMS[arm]["none"] else None}

    rows = list(zip(use["id"], use["label"], use["split"]))
    recs = []
    for i, l, s in rows:
        sc = {c: v[0] for c, v in refs.class_scores(X[i]).items()}
        z = np.array([sc[c] for c in C]) / 0.05
        p = np.exp(z - z.max()); p /= p.sum()
        recs.append({"id": i, "split": s, "label": l, "arm": "D", "pred": C[int(p.argmax())], "confidence": float(p.max()),
                     "letter_mass": 1.0, "probs": json.dumps(dict(zip(C, p.round(4).tolist())))})
    timing = {}
    for arm in ARMS:
        t = time.time()
        recs += run_jobs(models, [(i, l, s, arm) for i, l, s in rows], classify)
        timing[arm] = round((time.time() - t) / len(rows) * len(models), 2)
        pd.DataFrame(recs).to_csv("predictions.csv", index=False)
        d = pd.DataFrame(recs); d = d[(d["arm"] == arm) & (d["split"] == "calib")]
        print(f"[{arm}] {timing[arm]}s per image per GPU; calib acc {(d['label'] == d['pred']).mean():.3f}", flush=True)
    preds = pd.DataFrame(recs)

    results = {"smoke": SMOKE, "dataset": DATASET, "model": MODEL, "shots_per_class": K, "cards_version": ds.pack["version"],
               "arm_config": ARMS, "seconds_per_image_per_gpu": timing, "reference_ids": ref["id"].tolist(), "arms": {}}
    for arm in ["D"] + list(ARMS):
        for split in ("calib", "test"):
            d = preds[(preds["arm"] == arm) & (preds["split"] == split)]
            s = summarize(d["label"].values, d["pred"].values, C)
            s.update(mean_confidence=float(d["confidence"].mean()), ece=ece(d["confidence"].values, (d["label"] == d["pred"]).values))
            results["arms"][f"{arm}_{split}"] = s
    json.dump(results, open("results.json", "w"), indent=1, default=str)

    final = list(ARMS)[-1]
    d = preds[(preds["arm"] == final) & (preds["split"] == "test")]
    samp = d.groupby("label").head(1 if SMOKE else N_EXPLAIN)

    def explain(m, job):
        i, label, probs = job
        ranked = sorted(probs, key=probs.get, reverse=True)
        views, legend = ds.view(i, ARMS[final]["view"])
        raw = m.generate(ds.system, agent.explain_parts(views, ranked[0], ds.pack, ranked[1], legend), max_new_tokens=260)
        rec = agent.output_record(f"{DATASET}:{i}", probs, agent.parse_json(raw), review_threshold=0.5)
        rec["true_class"] = label
        return rec

    if not len(samp):
        return write_table(results)
    t = time.time()
    out = run_jobs(models, [(i, l, json.loads(p)) for i, l, p in zip(samp["id"], samp["label"], samp["probs"])], explain, every=20)
    with open("outputs.jsonl", "w") as f:
        for o in sorted(out, key=lambda o: o["image_id"]):
            f.write(json.dumps(o) + "\n")
    ok = np.array([o["predicted_classes"][0] == o["true_class"] for o in out])
    flag = np.array([any(isinstance(c, dict) and str(c.get("met")).lower() == "no" for c in o["criteria_check"]) for o in out])
    results["explanations"] = {"n": len(out), "arm": final, "valid_json_rate": float(np.mean([o["explanation"] is not None for o in out])),
                               "n_wrong": int((~ok).sum()),
                               "criteria_fail_rate_when_wrong": float(flag[~ok].mean()) if (~ok).any() else None,
                               "criteria_fail_rate_when_right": float(flag[ok].mean()) if ok.any() else None,
                               "seconds_each_per_gpu": round((time.time() - t) / len(out) * len(models), 1)}
    print("explanations", results["explanations"], flush=True)
    json.dump(results, open("results.json", "w"), indent=1, default=str)

    write_table(results)


def write_table(results):
    lines = ["| Arm | Split | n | Accuracy | Macro-F1 | Mean confidence | ECE |", "|---|---|---|---|---|---|---|"]
    for k, s in results["arms"].items():
        a, sp = k.rsplit("_", 1)
        lines.append(f"| {a} | {sp} | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['mean_confidence']:.3f} | {s['ece']:.3f} |")
    open("results.md", "w").write(f"{DATASET}, model {MODEL}, {K} example images per class. Arms: {json.dumps(ARMS)}\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
