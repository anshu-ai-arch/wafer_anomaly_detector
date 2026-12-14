"""One-GPU final evaluation of a frozen, bounded SpecAgent configuration."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from experiments.part8_orchestrator_eval import CachedEmbeddings, sample
from experiments.part8_score_cases import score_cases
from specagent.agent import Labeler, References
from specagent.datasets import get
from specagent.embed import Embedder
from specagent.orchestrator import Orchestrator
from specagent.vlm import VLM


def main():
    start = time.monotonic()
    encoder = Embedder("facebook/dinov2-base", "cuda:0")
    prepared = []
    for dataset, view, shortlist in (("carinthia_s", "full", 2), ("wm811k", "clusters", 3)):
        ds = get(dataset)
        ref, calib = sample(ds.items, "ref", 5), sample(ds.items, "calib", 5)
        test = pd.concat([group.sample(n=3, random_state=150)
                          for _, group in ds.items[ds.items.split == "test"].groupby("label")])
        groups = [set(frame.id) for frame in (ref, calib, test)]
        assert all(not groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        images = [[ds.view(i, view)[0][0] for i in frame.id] for frame in (ref, calib, test)]
        embeddings = [encoder.images(items, batch=8) for items in images]
        refs = References(images[0], ref.label, embeddings[0], ds.classes)
        scores = (embeddings[1] @ embeddings[0].T).max(axis=1)
        threshold = float(np.quantile(scores, .05, method="lower"))
        cache = CachedEmbeddings(dict(zip(map(id, images[2]), embeddings[2])))
        prepared.append((dataset, view, shortlist, ds, ref, calib, test, images[2], refs, cache, threshold))
        print(f"Prepared {dataset}: {len(test)} test images", flush=True)
    del encoder
    torch.cuda.empty_cache()
    model_name = "Qwen/Qwen3.5-4B"
    model = VLM(model_name, "cuda:0")
    summary = {"model": model_name, "datasets": {}, "candidate_threshold": .85}
    for name, view, shortlist, ds, ref, calib, test, images, refs, cache, threshold in prepared:
        labeler = Labeler(model, ds.pack, ds.system, refs, cache, shortlist=shortlist,
                          review_threshold=.85)
        orchestrator = Orchestrator(labeler, ds.pack["cards"], novelty_threshold=threshold)
        truth = {str(i): [label] for i, label in zip(test.id, test.label)}
        rows = []
        with open(f"{name}.jsonl", "w") as output:
            for identifier, image in zip(test.id, images):
                evidence = ({"kind": "unverified_sem"} if name == "carinthia_s"
                            else {"kind": "wafer_map", "map": ds._maps[identifier]})
                row = orchestrator.label(image, str(identifier), measurement_input=evidence)["case_file"]
                rows.append(row)
                output.write(json.dumps(row | {"truth": truth[str(identifier)]}, allow_nan=False) + "\n")
                output.flush()
                print(f"{name}: {len(rows)}/{len(test)}", flush=True)
        stats = score_cases(rows, truth)
        stats["candidate_correct"] = sum(row["predicted_classes"] == truth[row["image"]] for row in rows)
        if name == "carinthia_s":
            assert all(row["route"] == "review" and row["measurement_source"] == "estimated" for row in rows)
        summary["datasets"][name] = {
            "view": view, "shortlist": shortlist, "novelty_threshold": threshold,
            "ordered_rules": False, "widen_shortlist": False,
            "reference_ids": list(map(str, ref.id)), "calibration_ids": list(map(str, calib.id)),
            "test_ids": list(truth), "metrics": stats,
        }
        summary["elapsed_seconds"] = round(time.monotonic() - start, 1)
        Path("final_eval.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(name, stats, flush=True)


if __name__ == "__main__":
    main()
