"""The labeler: how a query image, the Defect Cards and a few example images
are turned into one prediction with confidence and explanation.

Pipeline for one image:
  1. shortlist  - similarity to the few reference examples (frozen DINOv2)
                  proposes the most likely classes
  2. decide     - the VLM sees the cards (and optionally one example image per
                  class) and picks a class; confidence = probability of the
                  chosen answer letter
  3. explain    - the VLM checks the chosen card criterion by criterion and
                  returns JSON; a failed check flags the image for review
"""
import json, re
import numpy as np

from . import cards as cardlib
from .vlm import LETTERS


class References:
    """The small labeled example set the customer provides."""

    def __init__(self, images, labels, embeddings, classes):
        self.images, self.labels, self.X, self.classes = images, np.asarray(labels), embeddings, classes

    def class_scores(self, x):
        """Best similarity to any example of each class, and the index of that example."""
        sim = self.X @ x
        best = {}
        for c in self.classes:
            idx = np.where(self.labels == c)[0]
            j = idx[np.argmax(sim[idx])]
            best[c] = (float(sim[j]), int(j))
        return best

    def shortlist(self, x, k):
        s = self.class_scores(x)
        return sorted(self.classes, key=lambda c: -s[c][0])[:k], s


NONE_OPTION = "None of the listed classes"


def decide_parts(img, order, pack, with_cards=True, examples=None, example_size=224, legend=None, none_option=False):
    """User-turn content for the decision. img: one PIL image or a list of views
    of the same item. examples: {class: PIL image} or None. legend overrides the pack's.
    none_option: add a last letter "None of the listed classes" (for shortlists), so
    the model can say the true class was not shown. The caller then reads
    len(order) + 1 letters; the last one is the "none" probability."""
    cards = {c["class"]: c for c in pack["cards"]}
    parts = [(legend or pack["image_legend"]) + "\n\n" + ("Class definitions" if with_cards else "Classes")
             + (" with one example image each" if examples else "") + ":\n"]
    for letter, cls in zip(LETTERS, order):
        parts.append(f"\n{letter}. {cls}" + (": " + cardlib.card_text(cards[cls]) if with_cards else "") + "\n")
        if examples:
            parts += [f"Example of {cls}:", examples[cls].resize((example_size, example_size))]
    if none_option:
        parts.append(f"\n{LETTERS[len(order)]}. {NONE_OPTION}: the image fits none of the classes above.\n")
    views = img if isinstance(img, list) else [img]
    parts += ["\n\nImage to classify:"] + views + ["\nWhich class does this image belong to? Answer with the letter only."]
    return parts


def explain_parts(img, cls, pack, runner_up=None, legend=None):
    card = next(c for c in pack["cards"] if c["class"] == cls)
    crit = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(card["criteria"]))
    alt = f' and why it is not "{runner_up}"' if runner_up else ""
    views = img if isinstance(img, list) else [img]
    return views + [f"{legend or pack['image_legend']}\n\nThis image was labeled \"{cls}\": {card['summary']}\n"
                    f"Criteria of this class:\n{crit}\n\n"
                    "Check the label against the image. Reply with one JSON object and nothing else:\n"
                    '{"observations": "<what is visible, one sentence>", '
                    '"criteria": [{"criterion": <number>, "met": "yes" | "no" | "unclear", "evidence": "<few words>"}], '
                    f'"explanation": "<why this class fits{alt}, at most two sentences>"}}']


def parse_json(raw):
    try:
        return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        return None


def output_record(image_id, probs, explanation_json, review_threshold, meta=None, top_k=3):
    """The machine-readable result for one image (the brief's expected output)."""
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    crit = (explanation_json or {}).get("criteria") or []
    failed = [c for c in crit if isinstance(c, dict) and str(c.get("met", "")).lower() == "no"]
    conf = float(ranked[0][1])
    reasons = (["confidence below threshold"] if conf < review_threshold else []) + \
              (["a class criterion was judged not met"] if failed else []) + \
              (["no valid explanation"] if explanation_json is None else [])
    return {"image_id": image_id, "predicted_classes": [ranked[0][0]], "confidence": round(conf, 4),
            "alternatives": [{"class": c, "probability": round(float(p), 4)} for c, p in ranked[1:top_k]],
            "explanation": (explanation_json or {}).get("explanation"),
            "observations": (explanation_json or {}).get("observations"),
            "criteria_check": crit, "needs_review": bool(reasons), "review_reasons": reasons,
            "metadata": meta or {}}


class Labeler:
    """The prototype labeler. Give it a VLM, a definition pack (Defect Cards) and
    optionally a few example images; call label() per image.

    label_mode "single": one class per image (shortlist -> decide -> explain).
    label_mode "multi":  one yes/no question per class, several classes may be returned."""

    def __init__(self, vlm, pack, system, refs=None, embedder=None, shortlist=0, label_mode="single",
                 review_threshold=0.5, temperature=1.0, engineer_notes=None, explain=True):
        self.vlm, self.pack, self.system, self.refs, self.embedder = vlm, pack, system, refs, embedder
        self.classes = [c["class"] for c in pack["cards"]]
        self.shortlist, self.mode, self.th, self.T = shortlist, label_mode, review_threshold, temperature
        self.notes, self.explain = engineer_notes, explain

    def _legend(self, meta):
        extra = ""
        if self.notes:
            extra += "\nEngineer notes: " + self.notes
        if meta:
            extra += "\nImage metadata: " + ", ".join(f"{k} = {v}" for k, v in meta.items())
        return self.pack["image_legend"] + extra

    def _calibrated(self, p):
        z = np.log(np.asarray(p, float) + 1e-6) / self.T
        z = np.exp(z - z.max())
        return z / z.sum()

    def label(self, image, image_id="image", meta=None):
        return self.label_with_retrieval(image, image_id, meta)

    def label_with_retrieval(self, image, image_id="image", meta=None, *, widen=False):
        legend = self._legend(meta)
        if self.mode == "multi":
            return self._label_multi(image, image_id, meta, legend)
        order, scores = list(self.classes), {}
        if self.refs is not None:
            x = self.embedder.images([image])[0]
            order, scores = self.refs.shortlist(x, len(self.classes))
        initial = order[:self.shortlist] if scores and self.shortlist else order

        def decide(candidates):
            examples = {c: self.refs.images[scores[c][1]] for c in candidates} if scores else None
            parts = decide_parts(image, candidates, self.pack, examples=examples, legend=legend)
            p, _ = self.vlm.choose(self.system, parts, len(candidates))
            return dict(zip(candidates, map(float, self._calibrated(p))))

        probs = decide(initial)
        first_best = max(probs, key=probs.get)
        attempts = [{"classes": initial, "candidate": first_best, "confidence": probs[first_best]}]
        selected = initial
        if widen and len(initial) < len(order) and (len(initial) == 1 or probs[first_best] < self.th):
            selected = order
            probs = decide(selected)
            best = max(probs, key=probs.get)
            attempts.append({"classes": selected, "candidate": best, "confidence": probs[best]})

        ranked = sorted(probs, key=probs.get, reverse=True)
        js = None
        if self.explain:
            runner_up = ranked[1] if len(ranked) > 1 else None
            js = parse_json(self.vlm.generate(self.system, explain_parts(image, ranked[0], self.pack, runner_up, legend), 260))
        all_probs = probs | {c: 0.0 for c in self.classes if c not in probs}
        rec = output_record(image_id, all_probs, js, self.th, meta)
        rec["shortlist"] = selected if scores and self.shortlist else None
        if scores:
            rec["retrieval"] = [{"class": c, "reference_index": scores[c][1],
                                 "similarity": scores[c][0]} for c in order]
            rec["shortlist_attempts"] = attempts
        if len(attempts) > 1:
            rec["needs_review"] = True
            rec["review_reasons"].append("widened shortlist used for review")
        return rec

    def _label_multi(self, image, image_id, meta, legend):
        cards = {c["class"]: c for c in self.pack["cards"]}
        conf = {}
        for c in self.classes:
            body = f'Class "{c}": {cards[c]["summary"]}\n' + "\n".join("  - " + k for k in cards[c]["criteria"])
            p, _ = self.vlm.choose(self.system, [image, f"{legend}\n\nAn image can belong to several classes at the same time.\n\n{body}\n\n"
                                                        "Does this image show this class (possibly together with others)?\nA. yes\nB. no\nAnswer with the letter only."], 2)
            conf[c] = round(float(p[0]), 4)
        pred = [c for c in self.classes if conf[c] >= 0.5]
        unsure = [c for c in self.classes if abs(conf[c] - 0.5) < 0.2]  # P(yes) between 0.3 and 0.7
        return {"image_id": image_id, "predicted_classes": pred, "class_confidence": conf,
                "confidence": round(float(np.prod([max(v, 1 - v) for v in conf.values()])), 4),
                "explanation": None, "needs_review": bool(unsure),
                "review_reasons": [f"uncertain about: {', '.join(unsure)}"] if unsure else [], "metadata": meta or {}}
