# %% [markdown]
# # SpecAgent demo: an AI agent that labels semiconductor defect images from written definitions
#
# The agent is given what a new engineer would get: a **definition document** (text, marked example
# images, accept/reject examples) and a **handful of example images**. It then labels new images and
# returns, for each one, the **class, a confidence score, a short explanation and machine-readable JSON**.
#
# Model: open-source `Qwen/Qwen3.5-4B` (Apache-2.0), running on one free Kaggle T4 GPU.
# Data: Carinthia-S, real SEM defect images (Kofler & Hasic, Zenodo 10.5281/zenodo.16895427, CC BY 4.0).

# %%
import json, numpy as np, pandas as pd, torch
from IPython.display import display, Markdown
from PIL import Image
from specagent import agent, datasets, learn, specdoc
from specagent.embed import Embedder
from specagent.vlm import VLM

ds = datasets.get("carinthia_s")
pack, C = ds.pack, ds.classes
img = lambda i: ds.view(i)[0][0]
rng = np.random.default_rng(0)
ref = ds.items[ds.items["split"] == "ref"]
ref = pd.concat([g.iloc[rng.permutation(len(g))[:5]] for _, g in ref.groupby("label")]).reset_index(drop=True)
print("classes:", C)
print("example images given to the agent:", ref["label"].value_counts().to_dict())

# %% [markdown]
# ## 1. The input: a customer-style definition document
# One page per class: written description, example images with the defect marked, and a reject example.
# (The dataset only has class numbers; names and text were written for this project from the dataset's public description.)

# %%
ref_clean = [img(i) for i in ref["id"]]
ref_marked = [specdoc.annotate(im, ds.box(i)) for im, i in zip(ref_clean, ref["id"])]
by_class = {c: np.flatnonzero(ref["label"].values == c) for c in C}
pages = {}
for c in C:
    other, reason = pack["reject_examples"][c]
    pages[c] = specdoc.page(c, pack["document_text"][c], [ref_marked[j] for j in by_class[c][:2]],
                            (ref_marked[by_class[other][0]], other, reason), size=(1000, 640))
for c in C[:2]:
    display(pages[c])

# %% [markdown]
# ## 2. Learn: the agent reads the pages and writes its own Defect Cards
# This mimics how an engineer studies the document and makes notes. The cards are plain JSON, so a person can review and correct them.

# %%
vlm = VLM("Qwen/Qwen3.5-4B", "cuda:0")
learned = {}
for c in C:
    card, raw = learn.card_from_page(vlm, pages[c])
    learned[c] = card
    print(json.dumps(card, indent=1))

# %% [markdown]
# ## 3. Label: class, confidence, explanation, JSON
# For each image the agent (a) shortlists the two most likely classes by similarity to the example images,
# (b) lets the VLM decide using the Defect Cards and the nearest example of each class,
# (c) checks the chosen class criterion by criterion and writes the explanation.
# Confidence is the probability the model gives to its answer (from its logits), not a number it writes in text.

# %%
enc = Embedder("facebook/dinov2-base", "cuda:0")
refs = agent.References(ref_clean, ref["label"].values, enc.images(ref_clean), C)
labeler = agent.Labeler(vlm, pack, ds.system, refs, enc, shortlist=2, review_threshold=0.8)
test = ds.items[ds.items["split"] == "test"].groupby("label").head(3)
records = []
for i, truth in zip(test["id"], test["label"]):
    rec = labeler.label(img(i), image_id=i, meta={"tool": "SEM review", "layer": "unstructured"})
    rec["true_class"] = truth
    records.append(rec)
    ok = "correct" if rec["predicted_classes"][0] == truth else "WRONG"
    display(img(i).resize((300, 300)))
    display(Markdown(f"**Predicted: {rec['predicted_classes'][0]}** (confidence {rec['confidence']:.2f}) - true class: {truth} - {ok}"
                     + (f" - **sent to human review**: {'; '.join(rec['review_reasons'])}" if rec["needs_review"] else "")
                     + f"\n\n> {rec['explanation']}"))

# %% [markdown]
# ### The machine-readable output for one image

# %%
print(json.dumps(records[0], indent=1))

# %%
acc = np.mean([r["predicted_classes"][0] == r["true_class"] for r in records])
print(f"{len(records)} demo images: accuracy {acc:.2f}, sent to review: {sum(r['needs_review'] for r in records)}")
with open("demo_labels.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

# %% [markdown]
# ## 4. Measured results (full test sets, see the evaluation report)
# | Setting | Result |
# |---|---|
# | SEM images, 5 examples per class, full agent | 97.8 % accuracy (DINOv2 nearest-example baseline: 94.9 %) |
# | SEM images, 1 example per class, VLM with cards + example | 85.4 % (baseline 76.3 %) |
# | Wafer maps, class names only -> with Defect Cards | 31.0 % -> 47.8 % |
# | Wafer maps, cards + examples / hybrid with baseline | 60.9 % / 66.2 % (baseline 49.3 %) |
# | Wafer maps, raw picture -> cleaned picture (same prompt) | 16 % -> 51 % |
#
# Limits: wafer-map accuracy is far below a classifier trained on hundreds of labels per class (85 %);
# the SEM benchmark has only four scored classes; definitions were written by us, not by a customer.
