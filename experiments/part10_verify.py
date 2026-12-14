"""Verify the matched wafer experiment and count pairwise changes."""
import argparse
from collections import Counter
import json
from pathlib import Path

ARMS = ("denoised_unordered", "denoised_ordered", "clusters_unordered", "clusters_ordered")


def verify(result):
    rows = result["rows"]
    if not rows or len(rows) != result["n"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("empty, incomplete, or duplicate wafer records")
    classes = set(result["rule_order"])
    for row in rows:
        if (set(row["arms"]) != set(ARMS) or set(row["option_order"]) != classes
                or row["truth"] not in classes
                or any(value["prediction"] not in classes for value in row["arms"].values())):
            raise ValueError(f"invalid comparison record for wafer {row['id']}")
    correct = {arm: [row["arms"][arm]["prediction"] == row["truth"] for row in rows]
               for arm in ARMS}
    counts = {arm: sum(values) for arm, values in correct.items()}
    if counts != result["correct"]:
        raise ValueError("summary counts do not match wafer records")
    contrasts = {
        "colors_without_order": ("denoised_unordered", "clusters_unordered"),
        "colors_with_order": ("denoised_ordered", "clusters_ordered"),
        "order_on_denoised": ("denoised_unordered", "denoised_ordered"),
        "order_on_clusters": ("clusters_unordered", "clusters_ordered"),
    }
    pairs = {}
    for name, (before, after) in contrasts.items():
        pairs[name] = {
            "fixed": sum(not old and new for old, new in zip(correct[before], correct[after])),
            "regressed": sum(old and not new for old, new in zip(correct[before], correct[after])),
        }
    return {"n": len(rows), "class_counts": dict(Counter(row["truth"] for row in rows)),
            "correct": counts, "paired_changes": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.result.read_text())), indent=2))
