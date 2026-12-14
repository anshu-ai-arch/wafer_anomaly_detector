"""Apply evidence tools and preserve a per-image decision trace."""
import math

from .criterion_tool import criterion_evidence
from .measure import reviewed_mask_measurements
from .rule_check import check_candidate, wafer_evidence


def _measure(image, entry):
    kind = entry.get("kind")
    if kind == "reviewed_mask":
        evidence = reviewed_mask_measurements(entry["mask"], review_id=entry["review_id"])
        if (len(entry["mask"][0]), len(entry["mask"])) != image.size:
            raise ValueError("reviewed mask dimensions differ from image")
        return evidence
    if kind == "wafer_map":
        return wafer_evidence(entry["map"])
    if kind == "unverified_sem":
        return {"source": "estimated", "reliable_for_rules": False}
    raise ValueError(f"unsupported measurement kind: {kind}")


class Orchestrator:
    def __init__(self, labeler, cards, *, widen_shortlist=False, novelty_threshold=None,
                 wafer_candidate=None):
        if novelty_threshold is not None and (not math.isfinite(novelty_threshold)
                                              or not -1 <= novelty_threshold <= 1):
            raise ValueError("novelty threshold must be a finite cosine similarity")
        self.novelty_threshold = novelty_threshold
        self.wafer_candidate = wafer_candidate
        self.labeler = labeler
        self.widen_shortlist = widen_shortlist
        self.cards = {card["class"]: card for card in cards}

    def label(self, image, filename, metadata=None, *, measurement_input=None):
        wafer_path = (self.wafer_candidate is not None and measurement_input is not None
                      and measurement_input.get("kind") == "wafer_map")
        if wafer_path:
            try:
                record = self.wafer_candidate.label(measurement_input["map"], image, filename)
                if any(name not in self.cards for name in record["predicted_classes"]):
                    raise ValueError("wafer candidate has no configured defect card")
            except (ValueError, KeyError) as exc:
                record = {"predicted_classes": [], "needs_review": True,
                          "review_reasons": [f"wafer classifier could not score input: {exc}"]}
        elif self.widen_shortlist:
            record = self.labeler.label_with_retrieval(image, filename, metadata, widen=True)
        else:
            record = self.labeler.label(image, filename, metadata)
        candidates = [self.cards[name] for name in record["predicted_classes"]]
        active = [card for card in candidates if card.get("numeric_rules")]
        reasons = list(record.get("review_reasons", []))
        if wafer_path:
            tools = [{"tool": "wafer_classifier",
                      "outcome": "completed" if record["predicted_classes"] else "unavailable"}]
        else:
            tools = [{"tool": "labeler", "outcome": "completed"}]
        loc_verification = record.get("wafer_classifier", {}).get("loc_verification")
        if loc_verification is not None:
            tools.append({"tool": "loc_verifier", "outcome": loc_verification["outcome"]})
        if record.get("retrieval"):
            tools.append({"tool": "retrieval", "outcome": "completed"})
        if len(record.get("shortlist_attempts", [])) > 1:
            tools.append({"tool": "shortlist_widening", "outcome": "completed"})
        novelty = None
        if self.novelty_threshold is not None:
            nearest = max((hit["similarity"] for hit in record.get("retrieval", [])), default=None)
            outcome = ("unknown" if nearest is None or not math.isfinite(nearest) else
                       "novel" if nearest < self.novelty_threshold else "within_reference")
            novelty = {"nearest_similarity": nearest if nearest is not None and math.isfinite(nearest) else None,
                       "threshold": self.novelty_threshold, "outcome": outcome}
            tools.append({"tool": "novelty", "outcome": outcome})
            if outcome != "within_reference":
                reasons.append(f"novelty screening: {outcome}")
        evidence = {}
        if measurement_input is not None:
            try:
                evidence = _measure(image, measurement_input)
                status = "available" if evidence["reliable_for_rules"] else "unverified"
                tools.append({"tool": "measurement", "outcome": status})
                if not evidence["reliable_for_rules"]:
                    reasons.append("measurement requires engineer review")
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                evidence = {"source": "invalid_input", "reliable_for_rules": False}
                tools.append({"tool": "measurement", "outcome": "invalid", "detail": str(exc)})
                reasons.append("invalid measurement input")
        elif active:
            tools.append({"tool": "measurement", "outcome": "missing"})

        checks = [check_candidate(card, evidence) for card in active]
        for check in checks:
            tools.append({"tool": "numeric_rules", "class": check["class"], "outcome": check["outcome"]})
            if check["needs_review"]:
                reasons.append(f"{check['class']} numeric criteria: {check['outcome']}")

        visual = []
        if len(candidates) == 1 and isinstance(record.get("criteria_check"), list):
            visual = criterion_evidence(candidates[0], record["criteria_check"])
            if visual:
                outcome = "pass" if all(item["outcome"] == "pass" for item in visual) else "review"
                tools.append({"tool": "visual_criteria", "outcome": outcome})
                if outcome == "review":
                    reasons.append("visual criteria are incomplete or unmet")

        needs_review = bool(record["needs_review"] or reasons)
        return {
            **record, "needs_review": needs_review, "review_reasons": reasons,
            "numeric_checks": checks,
            "case_file": {
                "schema_version": 1, "image": filename,
                "predicted_classes": record["predicted_classes"],
                "confidence": record.get("confidence"),
                "shortlist": record.get("shortlist"),
                "retrieval": record.get("retrieval", []),
                "shortlist_attempts": record.get("shortlist_attempts", []),
                "measurement_source": evidence.get("source"),
                "review_id": evidence.get("review_id"),
                "novelty": novelty,
                "numeric_checks": checks, "visual_checks": visual, "tools": tools,
                "route": "review" if needs_review else "accepted_by_pipeline",
                "review_reasons": reasons,
                **({"wafer_classifier": record["wafer_classifier"]}
                   if "wafer_classifier" in record else {}),
            },
        }
