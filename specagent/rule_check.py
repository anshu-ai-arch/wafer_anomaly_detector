"""CPU entry point for scoring a candidate's numeric rules against raw evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .measure import reviewed_mask_measurements, sem_measurements, wafer_measurements
from .rules import evaluate_card


def wafer_evidence(values):
    wm = np.asarray(values)
    if wm.ndim != 2 or not wm.size or not np.isin(wm, [0, 1, 2]).all():
        raise ValueError("expected a nonempty 2D wafer map using 0, 1, and 2")
    measured = wafer_measurements(wm)
    units = {
        "fail_fraction": "fraction", "n_clusters": "count",
        "largest_cluster_share": "fraction", "isolated_fail_share": "fraction",
    }
    return {**measured, "source": "wafer_bin_map",
            "reliable_for_rules": measured["found"], "units": units}


def check_candidate(card, evidence):
    """Return an audit record. Only a complete numeric pass clears review."""
    result = evaluate_card(card, evidence)
    return {**result, "measurement_source": evidence.get("source"),
            "review_id": evidence.get("review_id"),
            "needs_review": result["outcome"] != "pass"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", required=True, type=Path, help="JSON customer rule card")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reviewed-mask", type=Path, help="approved 0/1 mask as a JSON array")
    inputs.add_argument("--wafer-map", type=Path, help="raw 0/1/2 map as a JSON array")
    inputs.add_argument("--sem-image", type=Path, help="image with unverified geometry")
    parser.add_argument("--review-id", help="approval record for --reviewed-mask")
    args = parser.parse_args(argv)
    if bool(args.review_id) != bool(args.reviewed_mask):
        parser.error("--review-id is required with --reviewed-mask and only valid there")
    try:
        card = json.loads(args.card.read_text())
        if args.reviewed_mask:
            raw = json.loads(args.reviewed_mask.read_text())
            evidence = reviewed_mask_measurements(raw, review_id=args.review_id)
        elif args.wafer_map:
            evidence = wafer_evidence(json.loads(args.wafer_map.read_text()))
        else:
            with Image.open(args.sem_image) as image:
                evidence = sem_measurements(image)["estimated"]
        result = check_candidate(card, evidence)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
