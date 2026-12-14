"""Numeric customer criteria with explicit provenance and three-way outcomes.

Rules provide evidence; they never override a label or manufacture confidence.
Unvalidated image estimates and oracle evaluation masks cannot authorize them.
"""
import math
import operator

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt,
       "<=": operator.le, "==": operator.eq}
TRUSTED_SOURCES = {"reviewed_mask", "validated_estimator", "wafer_bin_map"}


def validate_rule(rule):
    if not isinstance(rule.get("id"), str) or not rule["id"]:
        raise ValueError("numeric rule requires a nonempty id")
    if not isinstance(rule.get("field"), str) or not rule["field"]:
        raise ValueError("numeric rule requires a measurement field")
    if rule.get("op") not in OPS:
        raise ValueError("unsupported numeric operator")
    value = rule.get("threshold")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("threshold must be a finite number")
    if not isinstance(rule.get("unit"), str) or not rule["unit"]:
        raise ValueError("numeric rule requires an explicit unit")


def evaluate_rule(rule, measurement):
    """Evaluate one field from a trusted measurement record, without eval().

    Record contract: source, reliable_for_rules, units mapping, measured fields.
    The caller must establish provenance; source names alone are insufficient.
    """
    validate_rule(rule)
    result = {"rule_id": rule["id"], "field": rule["field"], "op": rule["op"],
              "threshold": rule["threshold"], "unit": rule["unit"],
              "source": measurement.get("source"), "outcome": "unknown", "value": None}
    if measurement.get("source") not in TRUSTED_SOURCES or measurement.get("reliable_for_rules") is not True:
        return result | {"reason": "measurement is not validated for rules"}
    if measurement.get("units", {}).get(rule["field"]) != rule["unit"]:
        return result | {"reason": "measurement unit missing or mismatched"}
    value = measurement.get(rule["field"])
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return result | {"reason": "measurement is missing or nonfinite"}
    passed = OPS[rule["op"]](value, rule["threshold"])
    return result | {"value": value, "outcome": "pass" if passed else "fail",
                     "reason": "numeric criterion evaluated"}


def evaluate_card(card, measurement):
    """All numeric criteria must pass; text criteria remain the VLM's job."""
    rules = card.get("numeric_rules", [])
    ids = [r.get("id") for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate numeric rule ids")
    checks = [evaluate_rule(rule, measurement) for rule in rules]
    outcomes = {c["outcome"] for c in checks}
    outcome = "fail" if "fail" in outcomes else "unknown" if not checks or "unknown" in outcomes else "pass"
    return {"class": card["class"], "outcome": outcome, "checks": checks,
            "scope": "numeric criteria only; not a class prediction"}
