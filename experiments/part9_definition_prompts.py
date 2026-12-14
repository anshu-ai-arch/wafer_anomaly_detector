"""Counterfactual prompts with fixed option order and anonymous class names."""


def definition_prompts(cards):
    """Build correct, swapped, and empty-definition controls.

    Use summary text only, because cross-reference criteria can disclose names.
    The returned mapping ties each anonymous option to its original class.
    """
    if not 2 <= len(cards) <= 26:
        raise ValueError("expected 2–26 class cards")
    labels = [card["class"] for card in cards]
    if len(set(labels)) != len(labels):
        raise ValueError("class cards must have unique names")
    summaries = [card["summary"] for card in cards]
    if any(not text.strip() for text in summaries):
        raise ValueError("class summaries must be nonempty")
    options = [chr(ord("A") + index) for index in range(len(cards))]
    prefix = "Classify the image using the options below. Answer with the option letter only."
    arms = {
        "no_definition": [""] * len(cards),
        "correct_definition": summaries,
        "swapped_definition": summaries[1:] + summaries[:1],
    }
    return {name: "\n".join([prefix, *(f"{key}. {value}".rstrip()
                                        for key, value in zip(options, definitions))])
            for name, definitions in arms.items()}, dict(zip(options, labels))
