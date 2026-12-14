"""Collect verified experiment evidence for the final evaluation."""
import json
from pathlib import Path

from experiments.part9_verify import verify as verify_definitions
from experiments.part10_verify import verify as verify_wafer
from experiments.part13_verify import verify as verify_corrections


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    return {
        "orchestrator": read("part8_orchestrator/summary.json")["datasets"],
        "definitions": verify_definitions(root / "part9_definitions/definition_eval.json"),
        "wafer_views": verify_wafer(read("part10_wafer_rules/wafer_rules_eval.json")),
        "corrections": verify_corrections(read("part13_corrections/correction_eval.json")),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
