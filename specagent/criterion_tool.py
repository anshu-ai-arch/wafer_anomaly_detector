"""Interpret visual criterion responses against the selected card."""


def criterion_evidence(card, responses):
    """Missing, malformed, or duplicate answers are treated as unclear."""
    checks = []
    for number, text in enumerate(card.get("criteria", []), 1):
        matches = [row for row in responses if isinstance(row, dict)
                   and type(row.get("criterion")) is int and row["criterion"] == number]
        answer = matches[0] if len(matches) == 1 else {}
        value = str(answer.get("met", "")).strip().lower()
        checks.append({"criterion": number, "text": text,
                       "outcome": {"yes": "pass", "no": "fail"}.get(value, "unknown")})
    return checks
