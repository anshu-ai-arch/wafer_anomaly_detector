"""Step 13 CPU dry run with recorded predictions and simulated reviewers."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from specagent.batch_memory import BatchMemory
from specagent.corrections import CorrectionLedger


def replay(rows):
    allowed = {label for case in rows for label in case["truth"]}
    count = 0
    with TemporaryDirectory() as temp:
        path = Path(temp) / "replay.sqlite"
        memory, ledger = BatchMemory(path), CorrectionLedger(path)
        originals = []
        for row in rows:
            case = {k: v for k, v in row.items() if k != "truth"}
            originals.append(case)
            memory.save("simulation", case)
            if case["route"] != "review" or case["predicted_classes"] == row["truth"]:
                continue
            proposal = ledger.propose("simulation", case["image"], row["truth"],
                                      reviewer="simulation-reviewer", reason="reference replay",
                                      allowed_labels=allowed)
            ledger.decide("simulation", case["image"], proposal["version"],
                          approver="simulation-approver", reason="reference replay", approve=True)
            assert ledger.approved_labels("simulation", case["image"]) == row["truth"]
            count += 1
        assert memory.load("simulation") == sorted(originals, key=lambda case: case["image"])
    return {"cases": len(rows), "simulated_approved_corrections": count,
            "original_cases_preserved": True, "simulated": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    with parser.parse_args().cases.open() as stream:
        print(json.dumps(replay([json.loads(line) for line in stream if line.strip()]), indent=2))
