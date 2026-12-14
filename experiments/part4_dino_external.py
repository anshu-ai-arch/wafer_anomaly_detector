"""Evaluate the frozen presence filter on independent SEM acquisitions."""
import argparse
import io
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from sklearn.linear_model import LogisticRegression
from specagent.embed import Embedder


def download(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, type=json.loads)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--adapt", action="store_true")
    args = ap.parse_args()
    if args.adapt and not args.recalibrate:
        ap.error("--adapt requires --recalibrate")
    torch.set_num_threads(4)
    repo = "YMLIU-BOOP/Anomaly-Dataset"
    index = json.loads(download(f"https://api.github.com/repos/{repo}/git/trees/{args.revision}?recursive=1"))
    groups = {}
    for entry in index["tree"]:
        parts = entry["path"].split("/")
        if len(parts) == 3 and parts[0] == "SEMdata" and parts[-1].endswith(".png"):
            groups.setdefault(parts[1], []).append(entry["path"])
    rng = np.random.default_rng(42)
    model = Embedder("facebook/dinov2-base", "cpu")
    def embed(paths):
        def images():
            for path in paths:
                url = f"https://raw.githubusercontent.com/{repo}/{args.revision}/{path}"
                with Image.open(io.BytesIO(download(url))) as im:
                    yield im.convert("RGB")
        return model.images(images(), batch=8)

    rows = []
    reserved = []
    calibration = []
    calibration_vectors = []
    training = []
    for label, candidates in sorted(groups.items()):
        paths = rng.choice(sorted(candidates), min(len(candidates), 40 if label in ("normal", "scratch") else 8),
                           replace=False).tolist()
        if args.recalibrate:
            unused = sorted(set(candidates) - set(paths))
            held_out = np.random.default_rng(125).choice(
                unused, min(len(unused), 80 if label == "normal" else 25 if label == "scratch" else 12),
                replace=False).tolist()
            if args.adapt:
                training.append((label, held_out))
                remainder = sorted(set(unused) - set(held_out))
                held_out = np.random.default_rng(126).choice(
                    remainder, min(len(remainder), 80 if label == "normal" else 12),
                    replace=False).tolist()
            reserved.append((label, held_out))
        x = embed(paths)
        score = expit(x @ np.asarray(args.gate["coef"]) + args.gate["intercept"])
        calibration_vectors.append((label, x))
        calibration.extend((label, float(x)) for x in score)
        positive = score >= args.gate["threshold"]
        rows.append(dict(label=label, n=len(paths), predicted_defect=int(positive.sum())))
        print(rows[-1], flush=True)
    if args.adapt:
        batches = [(label, embed(paths)) for label, paths in training if paths]
        classifier = LogisticRegression(class_weight="balanced", max_iter=500)
        classifier.fit(np.concatenate([x for _, x in batches]),
                       np.concatenate([np.full(len(x), label != "normal") for label, x in batches]))
        args.gate["coef"] = classifier.coef_[0]
        args.gate["intercept"] = classifier.intercept_[0]
        calibration = [(label, float(score)) for label, x in calibration_vectors
                       for score in classifier.predict_proba(x)[:, 1]]
    if args.recalibrate:
        clean = np.sort([v for label, v in calibration if label == "normal"])
        # Leave at most 5% calibration clean scores at or above threshold.
        threshold = float(np.nextafter(clean[-(int(.05*len(clean))+1)], np.inf))
        rows = []
        for label, paths in reserved:
            if not paths:
                continue
            x = embed(paths)
            score = expit(x @ np.asarray(args.gate["coef"]) + args.gate["intercept"])
            rows.append(dict(label=label, n=len(paths), predicted_defect=int((score >= threshold).sum())))
            print(rows[-1], flush=True)
        args.gate["threshold"] = threshold
    Path("external_summary.json").write_text(json.dumps(dict(
        repo=repo, revision=args.revision, recalibrated=args.recalibrate, adapted=args.adapt, threshold=args.gate["threshold"], classes=rows), indent=2))


if __name__ == "__main__":
    main()
