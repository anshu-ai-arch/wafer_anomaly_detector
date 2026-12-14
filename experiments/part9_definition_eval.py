"""Small matched real-model definition experiment on Carinthia test images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.part9_definition_prompts import definition_prompts
from experiments.part9_rule_counterfactual import main as check_rules
from specagent.datasets import CarinthiaS
from specagent.vlm import VLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    device = parser.parse_args().device
    if device == "cpu":
        torch.set_num_threads(4)
    check_rules()
    ds = CarinthiaS()
    test = ds.items[ds.items.split == "test"]
    sample = test.groupby("label", group_keys=False).sample(n=3, random_state=93)
    model_id = "Qwen/Qwen3.5-4B"
    vlm = VLM(model_id, device, dtype=torch.bfloat16 if device == "cpu" else torch.float16)
    rng = np.random.default_rng(93)
    rows = []
    for item in sample.itertuples(index=False):
        cards = [ds.pack["cards"][i] for i in rng.permutation(len(ds.pack["cards"]))]
        prompts, options = definition_prompts(cards)
        labels = list(options.values())
        image = ds.view(item.id, "full")[0][0]
        row = {"id": str(item.id), "truth": item.label, "options": options, "arms": {}}
        for arm, prompt in prompts.items():
            scores, mass = vlm.choose(ds.system, [image, prompt], len(labels))
            index = int(np.argmax(scores))
            row["arms"][arm] = {"slot_label": labels[index],
                                "shown_definition_label": (labels[(index + 1) % len(labels)]
                                    if arm == "swapped_definition" else labels[index] if arm == "correct_definition" else None),
                                "confidence": float(scores[index]), "letter_mass": float(mass)}
        rows.append(row)
        print(f"Completed {len(rows)}/{len(sample)}", flush=True)
    counts = {}
    for arm in prompts:
        counts[arm] = {"correct_slot": sum(row["arms"][arm]["slot_label"] == row["truth"] for row in rows),
                       "correct_definition": (None if arm == "no_definition" else sum(
                           row["arms"][arm]["shown_definition_label"] == row["truth"] for row in rows))}
    counts["changed_slot_when_swapped"] = sum(
        r["arms"]["correct_definition"]["slot_label"] != r["arms"]["swapped_definition"]["slot_label"] for r in rows)
    Path("definition_eval.json").write_text(json.dumps(
        {"model": model_id, "device": device, "dataset": "carinthia_s", "split": "test", "n": len(rows),
         "counts": counts, "rows": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
