"""Read saved cases to seed Step 11 novelty and batch-memory evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path


def batch_audit(cases):
    ids = set()
    routes = Counter()
    review_reasons = Counter()
    similarities = []
    for case in cases:
        image = case["image"]
        if image in ids:
            raise ValueError(f"duplicate case: {image}")
        ids.add(image)
        routes[case["route"]] += 1
        if case["route"] == "review":
            review_reasons.update(set(case.get("review_reasons", [])))
        retrieval = case.get("retrieval", [])
        if retrieval:
            nearest = max(retrieval, key=lambda hit: hit["similarity"])
            similarities.append({"image": image, "nearest_class": nearest["class"],
                                 "similarity": nearest["similarity"], "route": case["route"]})
    return {"cases": len(ids), "routes": dict(routes), "review_reasons": dict(review_reasons),
            "lowest_similarity_cases": sorted(similarities, key=lambda row: row["similarity"])[:5],
            "novelty_threshold_calibrated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_log", type=Path)
    args = parser.parse_args()
    with args.case_log.open() as stream:
        print(json.dumps(batch_audit(json.loads(line) for line in stream if line.strip()), indent=2))


if __name__ == "__main__":
    main()
