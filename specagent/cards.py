"""Defect Cards: one structured definition per class, built from the customer's
definition pack. This is the form in which definitions are given to the VLM."""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(dataset):
    return json.loads((ROOT / "definitions" / dataset / "cards.json").read_text())


def card_text(card):
    lines = [card["summary"]]
    lines += ["  - must show: " + c for c in card["criteria"]]
    lines += ["  - " + c for c in card.get("not_this_class", [])]
    return "\n".join(lines)
