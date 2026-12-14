"""Phase 5 (brief Task 4): in which form should defect definitions and examples
be given to the VLM? Carinthia-S SEM images, all classes offered, no shortlist,
so only the context changes between arms.

  C0  class names only
  C1  the definition document pages given as pictures (text + marked examples + reject example)
  C2  the document's text, as extracted prose
  C3  hand-written Defect Cards
  C3L Defect Cards the VLM wrote itself from the pages (Mode A - Learn)
  C4  cards + one clean example image per class
  C4a cards + example images with the defect marked (red box + arrow)
  C4c cards + example images cropped to the defect
  C5  C4 + one reject example per class with the reason
Writes predictions.csv, learned_cards.json, results.json, results.md.
The document pages are built in memory from the reference examples and are not written to the output."""
import json, sys, time, zlib
import numpy as np
import pandas as pd
import torch

from specagent import agent, cards as cardlib, datasets, learn, specdoc
from specagent.embed import Embedder
from specagent.eval.metrics import ece, summarize
from specagent.parallel import run_jobs, warm_up
from specagent.vlm import LETTERS, VLM

SMOKE = "--smoke" in sys.argv
arg = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
MODEL, K = arg("model", "Qwen/Qwen3.5-4B"), int(arg("shots", 5))
ARMS = arg("arms", "C0,C1,C2,C3,C3L,C4,C4a,C4c,C5").split(",")


def main():
    ds = datasets.get("carinthia_s")
    C, items, pack = ds.classes, ds.items, ds.pack
    rng = np.random.default_rng(0)
    ref = items[items["split"] == "ref"]
    ref = pd.concat([g.iloc[rng.permutation(len(g))[:K]] for _, g in ref.groupby("label")]).reset_index(drop=True)
    use = items[items["split"].isin(["calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(2).reset_index(drop=True)
    img = lambda i: ds.view(i)[0][0]
    ref_clean = [img(i) for i in ref["id"]]
    ref_box = [ds.box(i) for i in ref["id"]]
    ref_marked = [specdoc.annotate(im, b) for im, b in zip(ref_clean, ref_box)]
    ref_crop = [specdoc.crop_to(im, b) for im, b in zip(ref_clean, ref_box)]
    by_class = {c: np.flatnonzero(ref["label"].values == c) for c in C}

    # the customer document: one page per class
    pages = {}
    for c in C:
        other, reason = pack["reject_examples"][c]
        pages[c] = specdoc.page(c, pack["document_text"][c], [ref_marked[j] for j in by_class[c][:2]],
                                (ref_marked[by_class[other][0]], other, reason), size=(1000, 640))

    enc = Embedder("facebook/dinov2-base")
    refs = agent.References(ref_clean, ref["label"].values, enc.images(ref_clean), C)
    X = dict(zip(use["id"], enc.images(img(i) for i in use["id"])))
    del enc
    torch.cuda.empty_cache()
    models = [VLM(MODEL, f"cuda:{i}") for i in range(torch.cuda.device_count())]
    warm_up(models, ds.system)

    # Mode A: the VLM writes its own cards from the pages
    t = time.time()
    learned, raws = {}, {}
    for c in C:
        card, raws[c] = learn.card_from_page(models[0], pages[c])
        learned[c] = card or {"class": c, "summary": c, "criteria": [], "not_this_class": []}
        learned[c]["class"] = c
    learned_pack = {**pack, "cards": [learned[c] for c in C]}
    json.dump({"cards": learned_pack["cards"], "raw": raws, "parsed_ok": {c: raws[c] is not None and bool(learned[c]["criteria"]) for c in C},
               "seconds": round(time.time() - t, 1)}, open("learned_cards.json", "w"), indent=1)
    print("learned cards:", json.dumps(learned_pack["cards"])[:1500], flush=True)

    L = pack["image_legend"]
    tail = lambda views: ["\n\nImage to classify:"] + views + ["\nWhich class does this image belong to? Answer with the letter only."]

    def build(i, arm):
        order = [C[j] for j in np.random.default_rng(zlib.crc32(str(i).encode())).permutation(len(C))]
        q = [img(i)]
        names = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, order))
        if arm == "C0":
            return order, agent.decide_parts(q, order, pack, with_cards=False)
        if arm == "C1":
            parts = [L + "\n\nThe customer's defect definition document, one page per class:\n"]
            for l, c in zip(LETTERS, order):
                parts += [f"\n{l}. {c}:", pages[c]]
            return order, parts + tail(q)
        if arm == "C2":
            doc = "\n\n".join(f"{l}. {c}. {pack['document_text'][c]}" for l, c in zip(LETTERS, order))
            return order, [f"{L}\n\nThe customer's defect definition document:\n\n{doc}"] + tail(q)
        if arm in ("C3", "C3L"):
            return order, agent.decide_parts(q, order, learned_pack if arm == "C3L" else pack)
        _, scores = refs.shortlist(X[i], len(C))
        src = {"C4": ref_clean, "C4a": ref_marked, "C4c": ref_crop, "C5": ref_clean}[arm]
        ex = {c: src[scores[c][1]] for c in order}
        legend = L + {"C4a": " In the example images a red box and arrow mark the defect; the image to classify has no marks.",
                      "C4c": " The example images are enlarged crops around the defect; the image to classify is the full picture."}.get(arm, "")
        parts = agent.decide_parts(q, order, pack, examples=ex, legend=legend)
        if arm == "C5":
            rej = []
            for c in order:
                other, reason = pack["reject_examples"][c]
                rej += [f"\nNot {c} (this one is {other}): {reason}", ref_clean[by_class[other][0]].resize((224, 224))]
            k = parts.index("\n\nImage to classify:")
            parts = parts[:k] + ["\n\nReject examples (look-alikes that do NOT belong to the class):"] + rej + parts[k:]
        return order, parts

    def classify(m, job):
        i, label, split, arm = job
        order, parts = build(i, arm)
        p, mass = m.choose(ds.system, parts, len(order))
        probs = dict(zip(order, map(float, p)))
        pred = max(probs, key=probs.get)
        return {"id": i, "split": split, "label": label, "arm": arm, "pred": pred, "confidence": probs[pred],
                "letter_mass": mass, "probs": json.dumps({c: round(probs[c], 4) for c in C})}

    rows = list(zip(use["id"], use["label"], use["split"]))
    recs, results = [], {"smoke": SMOKE, "model": MODEL, "shots_per_class": K, "seconds_per_image_per_gpu": {}, "arms": {}}
    for arm in ARMS:
        t = time.time()
        recs += run_jobs(models, [(i, l, s, arm) for i, l, s in rows], classify)
        results["seconds_per_image_per_gpu"][arm] = round((time.time() - t) / len(rows) * len(models), 2)
        d = pd.DataFrame(recs)
        d.to_csv("predictions.csv", index=False)
        for split in ("calib", "test"):
            e = d[(d["arm"] == arm) & (d["split"] == split)]
            s = summarize(e["label"].values, e["pred"].values, C)
            s.update(ece=ece(e["confidence"].values, (e["label"] == e["pred"]).values))
            results["arms"][f"{arm}_{split}"] = s
            print(f"[{arm} {split}] acc {s['accuracy']:.3f} macro-F1 {s['macro_f1']:.3f}", flush=True)
        json.dump(results, open("results.json", "w"), indent=1, default=str)
    lines = ["| Context | Split | n | Accuracy | Macro-F1 | ECE | s/image |", "|---|---|---|---|---|---|---|"]
    for k, s in results["arms"].items():
        a, sp = k.rsplit("_", 1)
        lines.append(f"| {a} | {sp} | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['ece']:.3f} | {results['seconds_per_image_per_gpu'][a]} |")
    open("results.md", "w").write(f"carinthia_s, model {MODEL}, {K} example images per class, all classes offered.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
