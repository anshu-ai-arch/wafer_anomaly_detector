import pytest

from specagent.rules import evaluate_rule, evaluate_card


RULE = {"id": "elongated", "field": "aspect_ratio", "op": ">", "threshold": 5., "unit": "ratio"}


def record(value=8):
    return {"aspect_ratio": value, "units": {"aspect_ratio": "ratio"},
            "source": "reviewed_mask", "reliable_for_rules": True}


def test_rule_boundary_and_changed_customer_threshold():
    assert evaluate_rule(RULE, record(5))["outcome"] == "fail"
    assert evaluate_rule(RULE, record(4))["outcome"] == "fail"
    assert evaluate_rule(RULE | {"threshold": 3}, record(4))["outcome"] == "pass"


@pytest.mark.parametrize("change", [{"source": "estimated"}, {"source": "oracle"},
                                   {"reliable_for_rules": False}, {"units": {"aspect_ratio": "pixels"}},
                                   {"aspect_ratio": float("nan")}, {"aspect_ratio": None}])
def test_unusable_measurements_are_unknown(change):
    assert evaluate_rule(RULE, record() | change)["outcome"] == "unknown"


def test_card_empty_unknown_and_duplicate_rules_rejected():
    assert evaluate_card({"class": "Scratch"}, record())["outcome"] == "unknown"
    assert evaluate_card({"class": "Scratch", "numeric_rules": [RULE]}, record())["outcome"] == "pass"
    with pytest.raises(ValueError):
        evaluate_card({"class": "Scratch", "numeric_rules": [RULE, RULE]}, record())
    with pytest.raises(ValueError):
        evaluate_rule(RULE | {"op": "__import__"}, record())


def test_rule_cli_uses_raw_wafer_measurements_and_routes_unverified_sem(tmp_path, capsys):
    import json
    from PIL import Image
    from specagent.rule_check import main

    card = tmp_path / "card.json"
    card.write_text(json.dumps({"class": "Candidate", "numeric_rules": [
        {"id": "failed-dies", "field": "fail_fraction", "op": ">", "threshold": .4, "unit": "fraction"}
    ]}))
    wafer = tmp_path / "wafer.json"
    wafer.write_text("[[0,2],[1,0]]")
    main(["--card", str(card), "--wafer-map", str(wafer)])
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "pass" and result["checks"][0]["value"] == .5
    sem = tmp_path / "sem.png"
    Image.new("L", (32, 32), 127).save(sem)
    main(["--card", str(card), "--sem-image", str(sem)])
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "unknown" and result["needs_review"]
