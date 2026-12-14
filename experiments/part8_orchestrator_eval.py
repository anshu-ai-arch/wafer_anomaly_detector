"""Bounded real-model comparison on fixed test IDs, with one CUDA model copy."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from experiments.part8_score_cases import score_cases
from specagent import agent, datasets
from specagent.embed import Embedder
from specagent.orchestrator import Orchestrator
from specagent.vlm import VLM


def sample(table, split, count):
    return pd.concat([group.sample(min(count, len(group)), random_state=82)
                      for _, group in table[table.split == split].groupby("label")])


class CachedEmbeddings:
    def __init__(self, values):
        self.values = values

    def images(self, images):
        return [self.values[id(image)] for image in images]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    start = time.monotonic()
    data = []
    encoder = Embedder("facebook/dinov2-base", "cuda:0")
    for name in ("carinthia_s", "wm811k"):
        dataset = datasets.get(name)
        reference = sample(dataset.items, "ref", 5)
        test = sample(dataset.items, "test", args.per_class)
        assert set(reference.id).isdisjoint(test.id)
        view = "full" if name == "carinthia_s" else "denoised"
        ref_images = [dataset.view(i, view)[0][0] for i in reference.id]
        images = [dataset.view(i, view)[0][0] for i in test.id]
        values = CachedEmbeddings(dict(zip(map(id, images), encoder.images(images))))
        refs = agent.References(ref_images, reference.label, encoder.images(ref_images), dataset.classes)
        data.append((name, dataset, reference, test, refs, images, values))
    del encoder
    torch.cuda.empty_cache()
    model_name = "Qwen/Qwen3.5-4B"
    vlm = VLM(model_name, "cuda:0")
    summary = {"model": model_name, "per_class_cap": args.per_class, "datasets": {}}
    for name, ds, ref, test, refs, images, values in data:
        truth = {str(i): [label] for i, label in zip(test.id, test.label)}
        stats = {"test_ids": list(truth), "reference_ids": [str(i) for i in ref.id], "arms": {}}
        labeler = agent.Labeler(vlm, ds.pack, ds.system, refs, values,
                                shortlist=2 if name == "carinthia_s" else 3, review_threshold=.65)
        for arm, widen in (("fixed", False), ("widen", True)):
            orch = Orchestrator(labeler, ds.pack["cards"], widen_shortlist=widen)
            cases = []
            with open(f"{name}_{arm}.jsonl", "w") as output:
                for i, image in zip(test.id, images):
                    evidence = ({"kind": "unverified_sem"} if name == "carinthia_s"
                                else {"kind": "wafer_map", "map": ds._maps[i]})
                    case = orch.label(image, str(i), measurement_input=evidence)["case_file"]
                    cases.append(case)
                    output.write(json.dumps(case | {"truth": truth[str(i)]}, allow_nan=False) + "\n")
            scores = score_cases(cases, truth)
            scores["candidate_accuracy"] = sum(c["predicted_classes"] == truth[c["image"]]
                                                for c in cases) / len(cases)
            if name == "carinthia_s":
                assert scores["reviewed"] == len(cases) and not scores["unverified_sem_accepts"]
            stats["arms"][arm] = scores
            print(name, arm, scores, flush=True)
        summary["datasets"][name] = stats
        summary["elapsed_seconds"] = round(time.monotonic() - start, 1)
        Path("summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
