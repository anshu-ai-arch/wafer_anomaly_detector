"""Verify persisted originals, simulated approvals, and paired test routes."""
import argparse
import json
from pathlib import Path


def verify(result):
    originals = {row["case"]["image"]: row for row in result["original_calibration"]}
    stored = {row["image"]: row for row in result["stored_calibration"]}
    if stored != {key: row["case"] for key, row in originals.items()}:
        raise ValueError("original cases differ from stored cases")
    before = {row["case"]["image"]: row for row in result["before"]}
    after = {row["case"]["image"]: row for row in result["after"]}
    if before.keys() != after.keys() or len(before) != result["before_n"]:
        raise ValueError("test comparison is incomplete or unmatched")
    if set(result["reference_ids"]) & (set(originals) | set(before)) or set(originals) & set(before):
        raise ValueError("reference, calibration and test overlap")
    for row in [*originals.values(), *before.values(), *after.values()]:
        if row["case"]["route"] != "review" or row["case"]["measurement_source"] != "estimated":
            raise ValueError("unverified SEM escaped review")
    expected = {key for key, row in originals.items() if row["case"]["predicted_classes"] != [row["truth"]]}
    edits = result["approved_corrections"]
    if {row["image"] for row in edits} != expected or len(edits) != len(expected):
        raise ValueError("approved corrections do not match reviewed errors")
    for row in edits:
        proposal, decision = row["events"]
        if (proposal["status"] != "proposed" or decision["status"] != "approved"
                or decision["proposal_version"] != proposal["version"]
                or decision["proposed_classes"] != [originals[row["image"]]["truth"]]):
            raise ValueError("invalid approval history")
    fixed = regressed = 0
    counts = [0, 0]
    for key, old in before.items():
        new = after[key]
        if old["truth"] != new["truth"]:
            raise ValueError("truth changed between arms")
        was = old["case"]["predicted_classes"] == [old["truth"]]
        now = new["case"]["predicted_classes"] == [new["truth"]]
        counts[0] += was
        counts[1] += now
        fixed += not was and now
        regressed += was and not now
    if counts != [result["before_correct"], result["after_correct"]]:
        raise ValueError("summary accuracy does not match cases")
    return {"calibration_cases": len(originals), "corrections": len(edits),
            "test_cases": len(before), "correct_before": counts[0], "correct_after": counts[1],
            "fixed": fixed, "regressed": regressed, "unverified_accepted": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(json.loads(parser.parse_args().result.read_text())), indent=2))
