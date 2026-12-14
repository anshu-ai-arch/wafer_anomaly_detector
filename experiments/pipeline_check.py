"""End-to-end check of the command-line labeler on Kaggle: writes a few
Carinthia-S images into the folder layout a user would have, runs
`python -m specagent.pipeline`, and reports the result. Images stay in /kaggle/tmp."""
import csv, json, os, pathlib, shutil, subprocess, sys
import numpy as np
import pandas as pd
from specagent import datasets

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = datasets.get("carinthia_s")
root = pathlib.Path("/kaggle/tmp/demo")
shutil.rmtree(root, ignore_errors=True)
rng = np.random.default_rng(0)
ref = ds.items[ds.items["split"] == "ref"]
for c, g in ref.groupby("label"):
    (root / "examples" / c).mkdir(parents=True)
    for i in g["id"].iloc[rng.permutation(len(g))[:5]]:
        ds.view(i)[0][0].save(root / "examples" / c / f"{i}.png")
(root / "images").mkdir()
test = ds.items[ds.items["split"] == "test"].groupby("label").head(3)
truth = {}
with open(root / "meta.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "tool", "process_step", "layer"])
    for i, l in zip(test["id"], test["label"]):
        ds.view(i)[0][0].save(root / "images" / f"{i}.png")
        truth[f"{i}.png"] = l
        w.writerow([f"{i}.png", "SEM review", "post-CMP", "unstructured layer"])
env = {**os.environ, "PYTHONPATH": SRC}
base = [sys.executable, "-m", "specagent.pipeline", "--images", str(root / "images"), "--pack", os.path.join(SRC, "definitions/carinthia_s/cards.json")]
rc1 = subprocess.run(base + ["--examples", str(root / "examples"), "--shortlist", "2", "--metadata", str(root / "meta.csv"),
                             "--notes", "Faint lines are easy to miss on this layer; look at the whole picture.", "--out", "labels_single.jsonl"], env=env).returncode
rc2 = subprocess.run(base + ["--label-mode", "multi", "--out", "labels_multi.jsonl"], env=env).returncode
out = [json.loads(l) for l in open("labels_single.jsonl")]
keys = {"image_id", "predicted_classes", "confidence", "explanation"}
summary = {"exit_codes": [rc1, rc2], "n": len(out), "all_have_required_fields": all(keys <= set(o) and o["explanation"] for o in out),
           "accuracy": float(np.mean([o["predicted_classes"][0] == truth[o["image_id"]] for o in out])),
           "needs_review": int(sum(o["needs_review"] for o in out)),
           "multi_n": sum(1 for _ in open("labels_multi.jsonl"))}
json.dump(summary, open("pipeline_check.json", "w"), indent=1)
print(summary); print(json.dumps(out[0], indent=1))
