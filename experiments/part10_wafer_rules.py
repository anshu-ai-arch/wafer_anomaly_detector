"""Matched 2x2 wafer test: cluster rendering and explicit rule order."""
import argparse
import json
from pathlib import Path

import numpy as np

from specagent.agent import decide_parts
from specagent.datasets import WM811K
from specagent.vlm import VLM

# Check global and distinctive shapes before ambiguous localized patterns.
RULE_ORDER = ("Near-full", "Edge-Ring", "Donut", "Scratch", "Center",
              "Edge-Loc", "Loc", "Random", "none")


def ordered_prompt(legend):
    pairs = ", ".join(f"{i + 1}. {name}" for i, name in enumerate(RULE_ORDER))
    return (f"{legend}\nCheck the criteria for each candidate in this priority order: "
            f"{pairs}. Select the first candidate whose criteria fit. "
            "Return its letter from the option list below.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    ds = WM811K()
    if set(RULE_ORDER) != set(ds.classes):
        raise ValueError("rule order must cover all wafer categories")
    subset = ds.items[ds.items.split == "test"].groupby("label").sample(
        n=args.per_class, random_state=104)
    rng = np.random.default_rng(104)
    model_name = "Qwen/Qwen3.5-4B"
    vlm = VLM(model_name, "cuda:0")
    rows = []
    for case in subset.itertuples(index=False):
        order = list(rng.permutation(ds.classes))
        row = {"id": int(case.id), "truth": case.label, "option_order": order, "arms": {}}
        for view in ("denoised", "clusters"):
            images, legend = ds.view(case.id, view)
            for ordered in (False, True):
                parts = decide_parts(images, order, ds.pack,
                                     legend=ordered_prompt(legend) if ordered else legend)
                scores, mass = vlm.choose(ds.system, parts, len(order))
                i = int(np.argmax(scores))
                row["arms"][f"{view}_{'ordered' if ordered else 'unordered'}"] = {
                    "prediction": order[i], "confidence": float(scores[i]), "letter_mass": float(mass)}
        rows.append(row)
        print(f"Completed {len(rows)}/{len(subset)}", flush=True)
    counts = {arm: sum(row["arms"][arm]["prediction"] == row["truth"] for row in rows)
              for arm in rows[0]["arms"]}
    Path("wafer_rules_eval.json").write_text(json.dumps(
        {"model": model_name, "split": "test", "n": len(rows), "correct": counts,
         "rule_order": RULE_ORDER, "rows": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
