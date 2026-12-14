# Project plan: SpecAgent, a defect labeler that learns from definitions

Working name: **SpecAgent**. Based on the brief (v2) and the prior-work report in `reports/`.

## Active checkpoint — 11 December 2026

### Step 9 verified definition comparison

Qwen3.5-4B scored 11/12 with correct anonymous definitions and 2/12 with
blank definitions on the same Carinthia-S images. When definitions rotated
between option slots, the model chose the correct definition's new slot in
9/12 cases, chose the original truth slot in 2/12, and changed its answer
slot in 11/12. All nine correct swapped choices were also correct in the
original definition position. Counts were recomputed from individual records.
This capped test supports definition following on this sample. See
`results/part9_definitions/definition_eval.json`. A CPU fallback was submitted
during the queue delay. The original GPU run finished and supplied these results.

### Step 8 real-model evaluation

A single Kaggle job evaluated Qwen3.5-4B using one CUDA model copy on
52 capped test-split images (four per class): 16 Carinthia-S SEM and 36
WM-811K wafers. The job script elapsed time was 1,632.9 seconds, excluding
queue time. Fixed and widened arms used identical image IDs. All metrics were
recomputed from per-image logs. Both SEM arms achieved 15/16 candidate
accuracy and reviewed all 16 unverified images. Wafers fixed achieved 24/36
candidate accuracy and widened achieved 20/36 (eight retries). Both reviewed
11/36 and accepted 25/36, with 18 correct and seven incorrect accepts.
Widening is opt-in and did not improve this capped sample. These results do
not establish production acceptance accuracy. See
`results/part8_orchestrator/summary.json`.

Step 9 CPU setup verified threshold changes from strict 5:1 to strict 8:1
on synthetic reviewed masks and generated fixed-order anonymous prompts for
correct, swapped, and blank definitions. The real-image definition test remains
pending.

### Domain-adapted DINO and masked SEM search

A new linear classifier on frozen DINO features was trained on the second
Long-Tailed SEM sample and calibrated on the first. A third, disjoint sample
had 16/80 clean false positives and 44/44 detected non-scratch defects. No
unused scratches remained in this release. The clean result exceeds the 5%
target. Source and results: `results/part4_dino_adapt/external_summary.json`.
This run used Kaggle CPU only.

The Long-Tailed release has confirmed SEM and clean images, but the public
tree at the tested revision contains class-folder images without mask files.
Carinthia-S has expert masks but was already used. INU microscopy modality
remains unverified. The open Zenodo microscopy collection (24402746) concerns
material microstructures rather than wafer scratch annotations. No qualifying
fresh masked SEM scratch set was verified. Automatic Step 5 wiring remains
gated on both validation checks.

### Independent masked dataset transfer

The [INU scratch segmentation archive](https://bridge.inu.ac.kr/ne/dataset/semiconductor_scratch_segmentation_dataset)
contains 749 paired images and masks. Acquisition as SEM could not be
verified. All 149 official validation masks were positive after fixed JPEG
binarization, so the split contains no usable clean negatives. Kaggle CPU
evaluation used a Carinthia reference-trained segmenter, pixel threshold 0.8,
and frozen DINO threshold 0.71734. Of 65 oracle-positive 5:1 cases, the
original, trimmed and cross-section methods detected 6, 16 and 36, with
3, 5 and 25 false positives respectively. DINO flagged 69/149 scratch-mask
positive images. This is a transfer benchmark and does not close Part 4.
See `results/part4_inu_audit/archive_audit.json` and
`results/part4_inu_transfer/transfer.json`. Automatic Step 5 wiring remains gated.

### Reviewed-mask fallback

`reviewed_mask_measurements` converts an independently approved binary mask
with a review record ID into unit-bearing numeric evidence. Empty and
unverified masks cannot authorize the Scratch criterion. Tests exercise the
existing rule evaluator with approved geometry. This fallback does not close
automated image-only validation or enable the orchestrator integration.

### Part 4 follow-up

The recalibrated DINO threshold (0.71734) was selected on the original external
sample, then evaluated on a disjoint sample from the same external source.
It flagged 16/80 clean images and 25/25 scratches, missing the 5% clean target.
See `results/part4_dino_recalib/external_summary.json`.

Median cross-section width recovered 5/7 oracle-positive calibration images
at pixel threshold 0.8 (versus 4/7 with trimmed projections) and raised false
positives from 4 to 9. Another setting recovered 6/7 with 23 false positives.
See `results/part4_scratch_sections/geometry.json`. The external image release
does not include reference masks for exact ratio validation, and all Carinthia-S
scratch images have already participated in earlier experiments. Both conditions
for orchestrator wiring remain open. These runs were CPU-only and the local
suite passed 29 tests.

### Independent DINO check and scratch ratio repair

The frozen Carinthia presence threshold (0.62448) was applied on Kaggle CPU to
the public Long-Tailed SEM Wafer Defect Dataset at a pinned revision. It flagged
10/40 normal images, detected 40/40 scratches, and flagged 111/113 defect images
overall. The 25% normal false positive rate fails the prior 5% clean target.
This measures the DINO gate itself. See `results/part4_dino_external/external_summary.json`.
The CPU geometry calibration experiment tested trimmed projection spans.
At mask threshold 0.8, 2.5% trimming per tail recovered 4/7 oracle-positive
images versus 2/7 untrimmed, with four false positives in either case.
No configuration recovered more than 4/7. These calibration results do not
qualify the method for deployment. See `results/part4_scratch_geometry/geometry.json`.
Automatic SEM numeric rules stay disabled while either validation fails.

### Mask-supervised held-out evaluation

A CPU random forest trained on pixels from 148 reference masks was evaluated
on 371 held-out images. The 314-image calibration split selected pixel threshold
0.8. None of the tried thresholds met the 5% calibration clean false-alarm target.
Reference, calibration and test IDs were verified disjoint. Median test IoU
was 0.606 for Scratch, 0.611 for Particle and 0.942 for Large irregular defect.
The Scratch ratio test recovered 6/12 oracle positives and was positive on 2/4
oracle negatives within the Scratch class.

A retrospective combination with cached DINO presence scores picked threshold
0.6245 using only the mask calibration rows. On the same previously inspected
test split it removed 11/68 clean false masks and retained all 303 defect masks.
The geometry errors remained. Treat the combined filter as exploratory until
validated on fresh images. Keep the orchestrator's automatic SEM numeric
rules disabled. Results and selection are in `results/part4_supervised_mask/`.
The CPU segmentation run exported only numerical artifacts.

### Adaptive-background follow-up

An adaptive clean-reference estimator now fits template amplitude and smooth
illumination with robust least squares, without query labels or masks. A CPU
smoke run and full 314-image calibration run completed; results are in
`results/part4_adaptive_calib/summary.json`. It uses 114 clean reference images.
Against the fast candidate on the same calibration images, clean false-region
rate fell from 43/45 to 3/45; large-defect median IoU improved from 0.747 to
0.829. Particle IoU fell from 0.392 to 0.375. Scratch IoU fell from 0.310 to
0.231, and only 3/11 scratches exceeded aspect ratio 5 (versus 2/11).
This is a partial improvement, not segmentation acceptance. No test evaluation
or orchestrator integration was performed. Keep numeric rule guards enabled.
Next work must target scratch geometry and residual false regions, using ref
for development and calib for selection before a fixed held-out test run.
Local regression suite remains 27/27 passing; all these Kaggle runs used CPU.

The original plan below is retained for history. The later user-approved plan
in `rules_anshu.md` has **15 parts over roughly 6–7 weeks**, with four grouped
GPU evaluation runs. The original eight-phase prototype and this upgrade are
different milestones; completion of the prototype does not complete the upgrade.

| Part | Scope | Verified checkpoint |
|---|---|---|
| 1 | Freeze baseline | Artifacts exist; both prediction SHA-256 hashes match |
| 2 | Bias and temperature calibration | Offline implementation/results exist; CLI integration pending |
| 3 | Shortlist correction, none option, conformal | Offline implementation/results exist; deployment integration and GPU none-option evaluation pending |
| 4 | SEM and wafer measurements | Full CPU evaluation exists; SEM estimated-mask reliability blocks auto rules; repair in progress |
| 5 | Numeric customer rules | Integrated into batch orchestrator; approved SEM and raw wafer evidence verified with CPU tests |
| 6 | Case file and orchestrator | CPU-verified case logging, measurement routing, numeric tools, and review fallback |
| 7 | Criterion, retrieval and shortlist tools | CPU-verified visual criteria, retrieval trace and one bounded shortlist retry |
| 8 | GPU Run 1: orchestrator evaluation | Complete: bounded Qwen3.5-4B comparison, all four case logs verified |
| 9 | Definition dependence and changed-rule experiments | Complete: CPU changed-rule check passed and GPU results verified on 12 SEM images |
| 10 | Cluster rendering and ordered rules; GPU Run 2 | Complete: four matched GPU arms verified on 18 wafers; cluster colors without ordering scored highest |
| 11 | Novelty detection and batch memory | Complete: cached DINO thresholds evaluated; SQLite batch persistence and review routing verified |
| 12 | Corrections, gated edits and versions | Complete: independent approval gate and append-only label correction history CPU verified |
| 13 | GPU Run 3: correction simulation | Complete: one simulated approved correction; 12/12 before and after; original records and SEM review verified on Kaggle outputs |
| 14 | Engineer review UI and offline kit | Offline kit: HTML review queue and correction commands verified on CPU; approvals are handled in the CLI |
| 15 | GPU Run 4, final evaluation/report/demo | Single bounded 39-case Kaggle job submitted and queued; per-case verifier and report/demo generator CPU-checked |

### Immediate blocker and acceptance criteria

The saved Part 4 run measured 2,975 SEM images and 4,904 wafer maps in 11,100
seconds. Clean SEM false-region rate was 0.947; 0.841 of clean images received
an estimated aspect ratio over 5. A numeric scratch rule must not consume this
geometry as established evidence. `sem_measurements` now labels it unverified,
and the new rule engine returns `unknown` for estimated and oracle sources.

Keep the original estimator and baseline results unchanged. Develop mask
candidates on ref/calib only; compare clean false regions, per-class overlap,
scratch aspect-ratio recovery and latency. A smoke run is only a code-path check.
Do not enable automatic SEM rules until a separate reliability validation passes.
Any negative presence screen remains uncertain rather than proof of a clean image.

Handover repair outcome: three CPU-only Kaggle smoke/diagnostic runs completed.
The coarse-background candidate is faster but does not improve mask quality.
All six sampled clean images had a full-width false region along the top edge.
A reference-background model suppresses the three held-out calibration clean
false regions but worsens compact-defect overlap, so it is not promoted either.
The mask blocker therefore remains open. Its unsafe downstream use is guarded;
the original estimator remains the default for reproducibility, with explicit
unverified provenance. All 27 local tests pass. Next: independently validate
presence screening and mask geometry before enabling a rule-driven label change;
continue Parts 5–7 with `unknown` measurement outcomes and review routing.

The first saved-embedding presence experiment uses 2,290 reference images and
916 calibration images, not the five-shot budget. Its 99% aggregate calibration
recall target hides low scratch recall (9/11); test recall is 12/16 for scratches.
Consequently the candidate is not enabled for automatic clean decisions.

### Other gaps found during handover

- The existing cards still contain size descriptions from the original pack.
  Ref-only measurement summaries alone do not remove leakage from those cards
  or retroactively fix old experiments. Prepare a new version and evaluate it.
- Conformal coverage depends on calibration/test exchangeability; it is not a
  per-image certainty guarantee, nor a production guarantee under distribution shift.
  The finite-sample quantile implementation was corrected during handover:
  use the exact rank and retain all classes when the required rank exceeds the
  calibration sample size. Regenerated results are in
  `results/part3_conformal_rank_fix/`; original results remain unchanged.
  In particular, class-conditional SEM sets are substantially larger for the
  small scratch calibration group. Do not reuse the old singleton claim for
  those corrected class-conditional sets.
- Multi-label performance was weak; valid JSON is not an explanation-quality audit.
- Human explanation review, real customer data/spec validation, repeated-seed
  evaluation, and the proposed correction loop remain open.
- This folder is not a Git repository; no commits or remote publication were made.

Raw data/model weights stay on Kaggle; local work uses code, tests and saved
numerical outputs. Do not infer that a past run is running from conversational
history: query its actual status before submitting duplicate work.

## 1. The one-line pitch

> In the public material of ADC vendors, a model learns what a defect class means only through many labeled images. SpecAgent reads the customer's written definitions and a handful of accept/reject examples, labels images with a calibrated confidence and an auditable reason, and tells the engineer where the definitions themselves are ambiguous.

**The core deliverable is exactly what the brief asks for**: an agent that labels defect images with an open-source VLM, using customer definitions as context, and outputs class(es), confidence, explanation and JSON. Everything in the brief is covered by Mode B, Mode A steps 1 to 2, and experiments Q1 to Q4. The definition audit (Mode A step 3) and the refine loop (Mode C) are **extras on top of the brief**, done only after the core works. Section 8 maps every line of the brief to this plan.

Why this framing and not just "a VLM that classifies defects":

- Research shows a prompted VLM does not beat a tuned vision model on a stable, well-labeled line. Claiming that would fail in front of people who build such models.
- The step nobody has automated is **definition to labels**: onboarding a new customer or a new defect class when there are almost no labeled images. That is where language helps and where a vision-only model has nothing to work with.
- So the agent is positioned as a **pre-labeler and definition auditor** that feeds the existing classifier, not a replacement for it.

## 2. What gets built

Three modes, one agent.

### Mode A: Learn (ingest a definition pack)

Input: a folder with PDFs/docs, annotated images, example images with descriptions, accept/reject examples, optional engineer notes.

1. Parse documents to text and images (Docling or PyMuPDF).
   - **Annotated images** (arrows, circles, drawings): the VLM is asked what the annotation points at and why, and that text goes into the card. The annotated image is kept as a teaching example; where a clean version or a crop of the marked region can be made, it is stored too.
   - **Example images with descriptions** and **accept/reject examples with explanations** keep their original text as the caption.
   - **Engineer notes** and **metadata** (tool, process step, layer) are optional fields; the pipeline runs without them.
2. The VLM converts everything into one **Defect Card** per class:

```json
{
  "class": "Particle",
  "appearance": "bright, compact, sharp-edged blob sitting on top of the pattern",
  "location": "anywhere; not aligned to pattern lines",
  "exclusion": "not smeared or film-like (that is Residue)",
  "confused_with": ["Residue", "In-film"],
  "accept_examples": [{"image": "p01.png", "caption": "..."}],
  "reject_examples": [{"image": "r03.png", "caption": "looks similar but smeared edge"}],
  "source": "customer_spec.pdf p.4",
  "version": 1
}
```

3. **Definition audit**: the agent reports classes whose cards overlap, examples that contradict their own definition, and classes with no reject example. This is the feature no vendor advertises.
4. A human approves or edits the cards. Cards are versioned.

### Mode B: Label (per image)

1. **Embed** the image with frozen DINOv2/DINOv3. Find nearest labeled examples.
2. **Shortlist** 3 to 4 candidate classes from the neighbours (keeps the prompt small).
3. **Show the defect clearly**: full image plus a crop of the defect region (review-SEM images are usually defect-centred; otherwise use a saliency/difference crop).
4. **Prompt the VLM** with: closed candidate list, the cards for those candidates, 1 to 2 captioned examples per candidate including one hard negative, the query image and crop, metadata if present.
5. **Structured output** through a JSON schema (vLLM structured outputs). The explanation is criterion-by-criterion against the card, so it can be audited.
6. **Confidence** from class-token probabilities, calibrated on a held-out set, combined with kNN agreement. The model's own stated confidence is never used.
7. **Route**: above threshold goes to auto-label; below goes to human review.

**Single-label and multi-label.** The brief allows both, so the pipeline has a `label_mode` setting:

- `single`: the VLM picks one class from the candidate list (steps above).
- `multi`: for each shortlisted class the VLM answers one yes/no question against that class's card ("does this image show Scratch as defined?"). Every class above its own calibrated threshold is returned, each with its own confidence and evidence. The same yes/no check doubles as the "shortlist then verify" prompting strategy in single-label mode.

Speed is not a goal (the brief accepts offline processing), so several VLM calls per image are fine.

Output per image:

```json
{
  "image_id": "lot12_w03_d0457.png",
  "predicted_classes": ["Particle"],
  "confidence": 0.91,
  "evidence": [
    {"criterion": "bright compact blob", "observed": true},
    {"criterion": "smeared or film-like edge", "observed": false}
  ],
  "explanation": "Compact bright blob with sharp edge on top of the line pattern; no smearing, which rules out Residue.",
  "alternatives": [{"class": "Residue", "confidence": 0.06}],
  "route": "auto_label",
  "card_versions": {"Particle": 2, "Residue": 1},
  "model": "<vlm name>", "strategy": "V4"
}
```

### Mode C: Refine (learn from corrections)

When a human corrects a label, the agent proposes an edit to the relevant card ("add: Particle can also appear dark in BSE mode"), the human approves, and the card version increments. This reproduces the one published mechanism for learning from feedback (DefectGPT's predict, feedback, reflect loop), started from customer definitions instead of from nothing.

## 3. Experiments (the evaluation report)

The report must answer four questions with numbers.

### Q1. Does each piece of context help? (ablation ladder)

| ID | Setup |
|---|---|
| B0 | Zero-shot CLIP/SigLIP (floor) |
| B1 | kNN on DINO embeddings |
| B2 | DINO + linear head, 10 to 15 images per class (the baseline to beat or match) |
| V0 | VLM, class names only |
| V1 | V0 + Defect Cards (text definitions) |
| V2 | V1 + 1 to 2 captioned examples per class + hard negative |
| V3 | V2 + defect crop |
| V4 | V3 + kNN shortlist (the full agent) |
| V5 | V4 after one round of Mode C refinement |
| H | Hybrid: fuse B2 and V4 scores |

Also vary shots (1, 2, 3, 5) and randomise rule/example order across 3 runs to measure instability.

Prompting-strategy arms on top of V3 (brief task 5): direct answer; describe-then-classify (chain-of-thought); shortlist-then-verify (yes/no per class); with and without metadata, on data that has it. Each is measured, none is assumed to help.

V3 is the **VLM-only agent** (no DINO anywhere). V4 adds retrieval. Both are reported, so the result for "an open-source VLM alone" is always visible.

### Q1b. What is the best way to hand definitions and examples to the VLM? (brief task 4)

Same model, same test set, only the form of the context changes:

| Arm | Definitions given as |
|---|---|
| C1 | Raw spec pages as images (no parsing) |
| C2 | Parsed plain text of the spec |
| C3 | Structured Defect Cards |
| C4 | Cards + example images with captions |
| C5 | C4 + reject examples with explanations |

And for reference images: annotated original (with arrows) versus clean image versus crop of the marked region.

### Q1c. Which open-source VLM? (brief task 1)

A comparison table of candidate VLMs (size, license, multi-image support, resolution, memory, published defect-benchmark scores) from the research, plus my own measured numbers for 2 to 3 of them on the V3 setup.

### Multi-label

Run `multi` mode on MixedWM38 (38 mixed wafer-map patterns built from 8 base defects). Metrics: per-class F1, sample-averaged F1, exact-match ratio, Hamming loss.

### Q2. When does the agent beat the vision baseline? (the headline chart)

**Label-efficiency curve**: accuracy versus labeled images per class (0, 1, 2, 5, 10, 15, 30) for B2 and V4. Expected shape: the agent leads at 0 to 5 images, the vision model catches up after that. The crossover point is the business answer: "for the first N labels of a new class, use the agent".

### Q3. Can the confidence be trusted?

- Reliability diagram and ECE, before and after calibration.
- **Risk-coverage curve**, reported in industry terms: "at 97% accuracy the agent auto-labels X% of images" (vendors quote targets of 95%+ automation at 96 to 98% accuracy).
- Stated confidence versus token probability, to show why the first is unusable.

### Q4. Are the explanations and the audit real?

- Explanation audit: 50 to 100 samples scored by hand. Is each cited cue actually visible? Does the reason match the card?
- Definition audit test: deliberately inject two overlapping definitions and some mislabeled examples; measure whether the agent flags them.

Standard metrics throughout: macro-F1, per-class confusion matrix, defect/no-defect triage and type naming scored separately, seconds per image.

The report closes with observations, strengths and failure cases (brief task 6): where the agent is reliably good, and a failure gallery with real images showing confused class pairs, wrong-but-fluent explanations, and cases where crop helped or hurt.

## 4. Data

| Dataset | Role | Note |
|---|---|---|
| Carinthia-S (Infineon/KAI, Zenodo) | Primary: real SEM images | CC BY 4.0. Classes are unnamed integers, so I write the definition pack myself, exactly like a customer onboarding. Merge or drop the two tiny classes. |
| WM-811K | Secondary: named classes, published numbers to compare | CC0. Wafer maps, not photographs. |
| MixedWM38 | Multi-label experiment | No open license stated and about half is generated; internal evaluation only, do not redistribute |
| DeepPCB | Optional industrial set: reference/test pairs, 6 named defects | MIT |
| MVTec AD defect types (via MMAD / VELM label sets) | Optional industrial sanity check against published numbers | Non-commercial research licence; evaluation only |
| Company data | Best case | Ask the mentor for a small sample with a real customer spec |

The report also includes the full **dataset catalogue** from the research (brief task 2): each dataset's image type, size, classes, licence and caveats, including the ones not used.

The definition pack I write for Carinthia-S (a short PDF with annotated images and accept/reject examples) is itself a deliverable: it shows the input format a customer would provide.

Splits are fixed up front: reference pool (for cards and examples), calibration set, test set. No image crosses sets.

## 5. Models and tools

- **VLM**: a Qwen-VL model in the 4 to 9B range for daily iteration; a ~27B model for the headline run; one second family (Gemma or InternVL) to show the result is not model-specific. All Apache-2.0. Check current versions on Hugging Face before downloading.
- **Embeddings**: DINOv2/DINOv3, SigLIP.
- **Serving**: vLLM with structured outputs. First technical check: do token log-probabilities work together with constrained decoding? If not, use a constrained single-token class choice and a separate call for the explanation.
- **Demo**: Gradio.
- **Hardware**: my laptop is a Mac M1 with 8 GB memory and about 10 GB free disk. It is the development machine only: code, DINO baselines on small sets, a tiny VLM (about 1 to 2B, 4-bit) for smoke tests on ~20 images, and the demo UI. All real experiments need a GPU: a 4 to 9B model fits on a 16 to 24 GB GPU; the 27B run needs about 48 GB or 4-bit quantization. Sources, in order of preference: a company GPU; free Colab or Kaggle notebooks (16 GB class GPU, public datasets only); an hourly rented GPU. The VLM sits behind one OpenAI-compatible endpoint, so the same code runs against a local tiny model or a remote GPU. Company images never go to Colab, Kaggle or any outside service without written permission.
- Training-free first. LoRA fine-tuning is future work, or a clearly separate arm if time allows, because small-data fine-tunes overfit in published attempts.

## 6. Repository

```
specagent/
  ingest/      # PDF + image parsing, card generation, definition audit
  cards/       # card schema, versioning
  retrieval/   # embeddings, kNN, shortlist
  vlm/         # model clients, prompts per strategy (V0..V5)
  agent/       # label pipeline, confidence, routing, refine loop
  eval/        # baselines B0..B2, metrics, calibration, plots
  app/         # Gradio demo
  configs/     # one YAML per experiment
  data/  reports/  tests/
```

Every experiment is one config file and one command, with results written to a table, so any number in the report can be regenerated.

## 7. Timeline (8 weeks; adjust to the actual internship length)

| Week | Work | Proof at end of week |
|---|---|---|
| 1 | Environment, GPU, data download, splits. Baselines B0 to B2 on Carinthia-S and WM-811K. | Baseline table |
| 2 | Write the definition pack. Card schema. VLM serving. V0 and V1. Logprob check. | First VLM numbers versus baseline |
| 3 | Examples, crop, shortlist: V2 to V4. Shot and order sweeps. Prompting-strategy arms. | Ablation table v1 |
| 4 | Confidence, calibration, routing. Label-efficiency curve. Multi-label mode on MixedWM38. **Mid-point review with mentor.** | The two headline charts + multi-label table |
| 5 | Mode A: card generation from PDF and annotated images. Context-format experiment (Q1b). Second and third VLM (Q1c). | Pack in, cards out; context and model tables |
| 6 | Extras: definition audit, Mode C refine loop, hybrid H. | V5 and H numbers |
| 7 | Gradio demo, explanation audit, failure gallery. | Working demo |
| 8 | Report, recommendations, slides, recorded demo, code cleanup. | Final hand-in |

Order matters: weeks 1 to 5 cover every line of the brief. Week 6 is extras. If time runs short, cut in this order: Mode C, hybrid H, definition audit. Nothing from weeks 1 to 5 is cut.

## 8. The brief, line by line

| Brief says | Where in this plan |
|---|---|
| PoC agent labels defect images with an open-source VLM | Mode B; V3 is VLM-only |
| Quality and explainability over speed | Evidence-per-criterion output, explanation audit (Q4); several calls per image allowed |
| Classification only | No detection or segmentation is built; the crop is only a view given to the classifier |
| Single-label or multi-label | `label_mode` single / multi; multi-label experiment on MixedWM38 |
| Offline processing acceptable | Batch CLI |
| Mimic how an engineer learns definitions | Mode A (read the spec, build cards); Mode C as extra |
| Input: PDFs or documents | Mode A step 1; Q1b arms C1 to C3 |
| Input: annotated images with arrows/drawings | Mode A step 1; annotated vs clean vs crop comparison |
| Input: example images with descriptions | Captioned examples in cards; arm C4 |
| Input: accept/reject examples with explanations | Reject examples in cards; arm C5 |
| Input: optional engineer notes | Optional card field |
| Input: optional metadata | Optional prompt field; with/without-metadata arm |
| Output: class(es), confidence, short explanation, JSON | Output schema in Mode B |
| Task 1: research open-source VLMs | Q1c comparison table + measured results on 2 to 3 models |
| Task 2: identify datasets | Dataset catalogue in the report; section 4 |
| Task 3: prototype inference pipeline | Mode B |
| Task 4: how to provide definitions and examples as context | Q1b |
| Task 5: evaluate prompting strategies | Q1 ladder and strategy arms |
| Task 6: observations, strengths, failure cases | Closing section of the report |
| Deliverable: prototype | SpecAgent CLI and pipeline |
| Deliverable: source code | Repo in section 6, README, configs, tests |
| Deliverable: evaluation report | Q1 to Q4, tables, two headline charts, failure gallery |
| Deliverable: demo | Gradio app + 5-minute recording |
| Deliverable: recommendations for future work | Section 10, updated with results |

Beyond the brief: DINO/CLIP baselines (needed to judge the VLM numbers), calibration, definition audit, refine loop, the prior-work report, and the sample definition pack.

**Demo script (5 minutes)**: upload a definition PDF; cards appear; the audit flags two overlapping classes; label a batch; show one confident label with evidence and one routed to review; correct it; the agent proposes a card edit; relabel and show the fix; end on the label-efficiency chart.

## 9. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Open VLM is weak at SEM type naming (one benchmark saw an open model collapse) | Lean on crop and shortlist; report triage and typing separately; hybrid H; an honest negative result with the baseline is still new public evidence |
| Carinthia classes hard to define in words | Describe from visual inspection, state this limitation, add WM-811K results |
| No large GPU | 4 to 9B model with 4-bit quantization; smaller test set |
| Logprobs unavailable with constrained decoding | Two-call design, or agreement across randomised-order runs as the confidence signal |
| Agent only matches kNN | Then its contribution is explanations, definition handling and day-zero classes; say so plainly |

## 10. Recommendations for future work (draft)

- Use agent labels to train the production vision model, and measure labels saved.
- LoRA fine-tune on company data once a few thousand labeled pairs exist.
- A vision-space comparison module for reference images instead of raw image pairs.
- Open-set handling: detect "none of the defined classes".
- Evaluation on real customer specs across several fabs.

## 11. Questions for the mentor before week 1

1. Can I get a small real sample: images plus an actual customer definition document?
2. Image type and typical class count?
3. Which GPU do I get?
4. Internship length and review dates?
5. Is "pre-labeler and definition auditor" the framing you want, or full auto-classification? Either way the core labeler is the same; only the emphasis of the report changes.
6. Any constraint on model licenses or on-prem only?
