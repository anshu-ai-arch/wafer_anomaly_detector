"""Recompute paired Step 9 comparisons from downloaded numerical records."""
import argparse
from collections import Counter
import json
from pathlib import Path


def verify(path):
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    if len(rows) != payload["n"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("unexpected case count or duplicate IDs")
    result = {}
    for arm in ("no_definition", "correct_definition", "swapped_definition"):
        slots, meanings = 0, 0
        for row in rows:
            labels = list(row["options"].values())
            outcome = row["arms"][arm]
            slot = labels.index(outcome["slot_label"])
            meaning = (None if arm == "no_definition" else
                       labels[(slot + int(arm == "swapped_definition")) % len(labels)])
            if meaning != outcome["shown_definition_label"]:
                raise ValueError("definition-to-slot mapping mismatch")
            slots += outcome["slot_label"] == row["truth"]
            meanings += meaning == row["truth"]
        result[arm] = {"correct_slot": slots,
                       "correct_definition": None if arm == "no_definition" else meanings}
    result["changed_slot_when_swapped"] = sum(
        row["arms"]["correct_definition"]["slot_label"] != row["arms"]["swapped_definition"]["slot_label"]
        for row in rows)
    if result != payload["counts"]:
        raise ValueError("reported counts differ from the per-image records")
    correct_vs_blank = Counter()
    follows_when_correct = 0
    for row in rows:
        arms = row["arms"]
        correct = arms["correct_definition"]["shown_definition_label"] == row["truth"]
        blank = arms["no_definition"]["slot_label"] == row["truth"]
        correct_vs_blank[("both_correct" if blank else "definition_only") if correct
                         else ("blank_only" if blank else "both_wrong")] += 1
        follows_when_correct += correct and arms["swapped_definition"]["shown_definition_label"] == row["truth"]
    return {"verified_counts": result,
            "class_counts": dict(Counter(row["truth"] for row in rows)),
            "paired_correct_vs_blank": dict(correct_vs_blank),
            "correct_in_both_definition_positions": follows_when_correct}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), indent=2))
