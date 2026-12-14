"""Score a held-out batch's labels and review routing against a truth manifest."""
import argparse
import json
from pathlib import Path


def score_cases(cases, truth):
    ids = [row["image"] for row in cases]
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(truth):
        raise ValueError("case IDs must match truth IDs exactly and occur once")
    accepted = [row for row in cases if row["route"] == "accepted_by_pipeline"]
    reviewed = [row for row in cases if row["route"] == "review"]
    if len(accepted) + len(reviewed) != len(cases):
        raise ValueError("unsupported case route")
    def correct(row):
        return set(row["predicted_classes"]) == set(truth[row["image"]])
    n_correct = sum(map(correct, accepted))
    return {
        "total": len(cases),
        "accepted": len(accepted),
        "reviewed": len(reviewed),
        "coverage": len(accepted) / len(cases),
        "accepted_accuracy": n_correct / len(accepted) if accepted else None,
        "incorrect_accepts": len(accepted) - n_correct,
        "shortlist_retries": sum(len(row.get("shortlist_attempts", [])) > 1 for row in cases),
        "unverified_sem_accepts": sum(row.get("measurement_source") == "estimated" for row in accepted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("truth", type=Path, help="JSON mapping from filenames to lists of labels")
    args = parser.parse_args()
    with args.cases.open() as file:
        cases = [json.loads(line) for line in file if line.strip()]
    print(json.dumps(score_cases(cases, json.loads(args.truth.read_text())), indent=2))


if __name__ == "__main__":
    main()
