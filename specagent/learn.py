"""Mode A - Learn: turn the customer's definition pages into Defect Cards, the
way a new engineer would read the document and write their own notes."""
from .agent import parse_json

PROMPT = ("This is one page of a customer's defect definition document. It describes one defect class with text, "
          "marked example images (red box and arrow point at the defect) and possibly a REJECT example of a look-alike.\n"
          "Write a Defect Card for this class as one JSON object and nothing else:\n"
          '{"class": "<class name exactly as written on the page>", "summary": "<one sentence>", '
          '"criteria": ["<what must be visible, 2 to 4 short items>"], '
          '"not_this_class": ["<If ..., it is <other class>>, 1 to 3 items"]}\n'
          "Use what the text says and what the example images show. Do not invent other class names.")


def card_from_page(vlm, page_image, max_new_tokens=400):
    raw = vlm.generate("You are a semiconductor defect review engineer studying a customer's defect definitions.", [page_image, PROMPT], max_new_tokens)
    card = parse_json(raw)
    ok = isinstance(card, dict) and isinstance(card.get("criteria"), list) and card.get("summary")
    if ok:
        card["criteria"] = [str(c) for c in card["criteria"]]
        card["not_this_class"] = [str(c) for c in card.get("not_this_class") or []]
    return (card if ok else None), raw
