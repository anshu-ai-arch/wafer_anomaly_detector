"""Phase 1: fixed data splits + vision-only baselines (B0 zero-shot CLIP/SigLIP,
B1 kNN, B2 linear probe, and the k-shot label-efficiency curve) on
Carinthia-S (real SEM) and WM-811K (wafer maps).

Writes to the current directory: splits_*.csv, emb_*.npz, results.json, results.md.
Raw images stay under /kaggle/tmp and are not part of the output."""
import json, sys, time
import numpy as np
import pandas as pd

from specagent.data import carinthia, wm811k
from specagent.data.splits import stratified_split
from specagent.embed import Embedder
from specagent.eval import baselines

ENCODERS = ["facebook/dinov2-base", "openai/clip-vit-base-patch16", "google/siglip-base-patch16-224"]
SMOKE = "--smoke" in sys.argv  # tiny run to check the code path

WM_DESCRIPTIONS = {
    "Center": "failed dies clustered at the center of the wafer",
    "Donut": "failed dies forming a ring around the center of the wafer",
    "Edge-Loc": "a localized cluster of failed dies at the edge of the wafer",
    "Edge-Ring": "failed dies forming a ring along the whole edge of the wafer",
    "Loc": "a localized cluster of failed dies away from the center and the edge",
    "Near-full": "failed dies covering almost the whole wafer",
    "Random": "failed dies scattered randomly over the whole wafer",
    "Scratch": "failed dies forming a thin line like a scratch",
    "none": "no defect pattern, only a few isolated failed dies",
}


def prepare_carinthia():
    df = carinthia.load()
    df["split"] = stratified_split(df["label"].values, seed=0, min_class=30)
    boxes = [carinthia.mask_box(p) for p in df["mask_path"]]
    df["defect_box"] = [json.dumps(b) for b, _ in boxes]
    df["defect_area_frac"] = [a for _, a in boxes]
    df[["filename", "label", "split", "defect_box", "defect_area_frac"]].to_csv("splits_carinthia.csv", index=False)
    use = df[df["split"].isin(["ref", "calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(12).reset_index(drop=True)
    from PIL import Image
    w, h = Image.open(df["image_path"][0]).size
    info = {"n_total": len(df), "image_size": [w, h],
            "class_counts": df["label"].value_counts().sort_index().to_dict(),
            "rare_classes_excluded": sorted(df.loc[df["split"] == "rare", "label"].unique().tolist()),
            "median_defect_area_frac": df.groupby("label")["defect_area_frac"].median().round(4).to_dict(),
            "split_rule": "stratified 50/20/30 ref/calib/test, seed 0 (dataset has no lot information)"}
    return use, (carinthia.open_image(p) for p in use["image_path"]), info, None


def prepare_wm811k():
    df = wm811k.load_split()
    counts = df["label"].value_counts().to_dict()
    df[["row", "lot", "waferIndex", "label", "split"]].to_csv("splits_wm811k.csv", index=False)
    use = df[df["split"].isin(["ref", "calib", "test"])].reset_index(drop=True)
    if SMOKE:
        use = use.groupby(["label", "split"]).head(12).reset_index(drop=True)
    info = {"n_labeled": len(df), "class_counts": counts,
            "split_rule": "by wafer lot (no lot in two splits) 50/20/30, capped at 300/100/200 per class, seed 0"}
    prompts = {"class_names": [f"a wafer map with a {c} defect pattern" for c in wm811k.CLASSES],
               "descriptions": [f"a wafer map with {WM_DESCRIPTIONS[c]}" for c in wm811k.CLASSES]}
    return use, (wm811k.render(m) for m in use["waferMap"]), info, prompts


def main():
    results = {"smoke": SMOKE, "datasets": {}}
    prepared = {}
    for name, prep in (("carinthia_s", prepare_carinthia), ("wm811k", prepare_wm811k)):
        t = time.time()
        use, images, info, prompts = prep()
        images = list(images)  # a few thousand small images; fits in memory
        info["used_per_split"] = use.groupby("split")["label"].value_counts().unstack(0).fillna(0).astype(int).to_dict()
        prepared[name] = (use, images, prompts)
        results["datasets"][name] = {"info": info, "encoders": {}}
        print(f"[{name}] prepared {len(use)} images in {time.time() - t:.0f}s", json.dumps(info, default=str)[:1500], flush=True)

    for enc_name in ENCODERS:
        enc = Embedder(enc_name)
        tag = enc_name.split("/")[-1]
        for name, (use, images, prompts) in prepared.items():
            t = time.time()
            X = enc.images(images)
            y, sp = use["label"].values, use["split"].values
            classes = sorted(np.unique(y).tolist())
            np.savez_compressed(f"emb_{name}_{tag}.npz", X=X.astype(np.float16), y=y, split=sp,
                                key=use["filename" if "filename" in use else "row"].values)
            r, c, te = sp == "ref", sp == "calib", sp == "test"
            res = baselines.full_pool(X[r], y[r], X[c], y[c], X[te], y[te], classes)
            res["kshot"] = baselines.kshot_curve(X[r], y[r], X[te], y[te], classes, seeds=2 if SMOKE else 5)
            if prompts and not enc.is_dino:
                for pname, plist in prompts.items():
                    res[f"zero_shot_{pname}"] = baselines.zero_shot(X[te], y[te], enc.texts(plist), wm811k.CLASSES)
            results["datasets"][name]["encoders"][tag] = res
            print(f"[{name}] {tag}: linear F1 {res['linear']['macro_f1']:.3f}, kNN5 F1 {res['knn_k5']['macro_f1']:.3f} "
                  f"({time.time() - t:.0f}s)", flush=True)
        del enc

    json.dump(results, open("results.json", "w"), indent=1, default=str)
    lines = ["| Dataset | Encoder | Zero-shot (names) | Zero-shot (descr.) | kNN k=5 | Linear, full pool | "
             + " | ".join(f"{k}-shot" for k in (1, 2, 5, 10, 15, 30)) + " |", "|" + "---|" * 12]
    for name, d in results["datasets"].items():
        for tag, res in d["encoders"].items():
            z = lambda k: f"{res[k]['macro_f1']:.3f}" if k in res else "n/a"
            lines.append(f"| {name} | {tag} | {z('zero_shot_class_names')} | {z('zero_shot_descriptions')} | "
                         f"{res['knn_k5']['macro_f1']:.3f} | {res['linear']['macro_f1']:.3f} | "
                         + " | ".join(f"{res['kshot'][str(k)]['linear']['macro_f1_mean']:.3f}" for k in (1, 2, 5, 10, 15, 30)) + " |")
    open("results.md", "w").write("Macro-F1 on the test split. k-shot = linear head on k labeled images per class, mean of 5 draws.\n\n"
                                  + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
