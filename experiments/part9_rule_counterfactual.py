"""Check that changing a customer rule changes only the intended decisions."""
import json

import numpy as np

from specagent.measure import reviewed_mask_measurements
from specagent.rule_check import check_candidate


def main():
    rows = []
    for ratio in (3, 5, 6, 8, 10):
        mask = np.zeros((64, 64), dtype=bool)
        mask[30:34, 2:2 + 4 * ratio] = True
        evidence = reviewed_mask_measurements(mask, review_id=f"synthetic-{ratio}")
        outcomes = {}
        for threshold in (5, 8):
            rule = {"id": "customer-aspect", "field": "aspect_ratio", "op": ">",
                    "unit": "ratio", "threshold": threshold}
            result = check_candidate({"class": "Scratch", "numeric_rules": [rule]}, evidence)
            observed = result["outcome"]
            assert observed == ("pass" if ratio > threshold else "fail")
            outcomes[str(threshold)] = observed
        rows.append({"measured_ratio": evidence["aspect_ratio"], "outcomes": outcomes})
    print(json.dumps({"synthetic": True, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
