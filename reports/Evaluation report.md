# Evaluation report: an AI agent that labels semiconductor defect images from written definitions

Proof of concept for the intern brief "AI Labeling Agent". All numbers below come from the result files in `results/`; every experiment can be re-run with the script named next to it.

## 1. Summary

**What was built.** A labeler that takes a definition pack (written class definitions as *Defect Cards*), a handful of example images, and optionally engineer notes and metadata, and returns for each image the predicted class(es), a confidence score, a short explanation and machine-readable JSON. It runs on an open-source VLM (Qwen3.5-4B, Apache-2.0) on one free Kaggle T4 GPU. It can also read a definition document page and write the Defect Cards itself.

**Main results** (test splits; the baseline is a frozen DINOv2 encoder that copies the label of the most similar example image, using exactly the same examples as the agent):

| Setting | Agent | Baseline |
|---|---|---|
| SEM images, 1 example per class (VLM with cards + example) | 85.4 % | 76.3 % |
| SEM images, 5 examples per class (full agent) | 97.8 % | 94.9 % |
| Wafer maps, 2 examples per class | 55.3 % | 39.0 % |
| Wafer maps, 5 examples per class (VLM + cards + examples / hybrid) | 60.9 % / 66.2 % | 49.3 % |
| Wafer maps, multi-label (micro-F1) | 0.445 | 0.631 (40 labeled wafers) |

**What we learned.**

1. With very few examples the agent beats the vision-only baseline on both datasets. On wafer maps the agent with 2 examples per class matches the baseline with 10.
2. Written definitions help on wafer maps (31.0 % to 47.8 %) but not measurably on the SEM set, where the class names already say most of it.
3. How the image is shown matters more than the prompt. Cleaning the wafer map before showing it raised accuracy from 16 % to 51 % with the same prompt. Giving example images cropped to the defect raised SEM accuracy from 85 % to 93 %; examples with a drawn box and arrow lowered it to 76 %.
4. The agent is not a replacement for a trained classifier when labels are plentiful: with 300 labeled wafer maps per class a simple linear model reaches 84 % accuracy, the agent 61 to 66 %. Multi-label labeling of mixed wafer maps failed.
5. All 271 explanations generated in the full runs were valid JSON. Whether the explanations are *true to the image* has not been audited by a person.

## 2. What was built

| Brief requirement | Where |
|---|---|
| Label defect images with an open-source VLM | `specagent/vlm.py`, `specagent/agent.py` |
| Inputs: definitions, annotated examples, accept/reject examples, notes, metadata | `definitions/`, `specagent/specdoc.py`, `Labeler(engineer_notes=..., meta=...)` |
| Output: class(es), confidence, explanation, JSON | `agent.output_record`, `python -m specagent.pipeline` |
| Single-label and multi-label | `Labeler(label_mode="single" / "multi")` |
| Mimic how an engineer learns the definitions | `specagent/learn.py` (reads a page, writes a Defect Card) |
| Offline processing | batch command-line tool, about 1 s per image for the label and 22 s with explanation on a T4 |

**How one image is labeled.** (1) *Shortlist*: similarity to the example images proposes the 2 to 3 most likely classes. (2) *Decide*: the VLM sees the Defect Cards of those classes and the nearest example image of each, and answers with one letter; the option order is shuffled per image. (3) *Explain*: the VLM checks the chosen card criterion by criterion and writes the explanation as JSON. (4) *Route*: low confidence or a failed criterion marks the image for human review.

**Confidence** is the probability the model assigns to its answer letter, read from the logits in a single forward pass. The research phase found that confidence numbers a VLM writes in text are not usable, so none are used.

Example output (command-line tool, SEM image):

```json
{"image_id": "02e7fc08....png", "predicted_classes": ["No visible defect"], "confidence": 0.9728,
 "alternatives": [{"class": "Scratch", "probability": 0.0272}],
 "observations": "The image displays a uniform, featureless grey surface with no discernible defects.",
 "criteria_check": [{"criterion": 1, "met": "yes", "evidence": "Uniform grey texture"},
                    {"criterion": 2, "met": "yes", "evidence": "No visible features"}],
 "explanation": "The image fits the 'No visible defect' class because it shows a uniform grey texture with no lumps, spots, craters, or lines. It is not a 'Scratch' because there are no linear features.",
 "needs_review": false, "metadata": {"tool": "SEM review", "process_step": "post-CMP", "layer": "unstructured layer"}}
```

## 3. Data and setup

| Dataset | Content | Used for | Test images |
|---|---|---|---|
| Carinthia-S (CC BY 4.0) | real SEM defect images, 480 x 480 | main benchmark | 371 |
| WM-811K (CC0) | wafer bin maps, 9 pattern classes | second domain | 1,614 |
| MixedWM38 (authors' copyright) | wafer maps with up to 4 patterns | multi-label, internal only | 600 |

- Each dataset has fixed `ref` / `calib` / `test` splits. Examples come from `ref`. Temperatures, thresholds and design choices (for example the wafer-map rendering) were chosen on `calib`. WM-811K is split by wafer lot so no lot appears in two splits.
- Carinthia-S has six numbered classes. Two have 8 and 4 images and are not scored. Of the rest, one class holds 87 % of the images, so it is capped at 200 per split; the Scratch class has only 16 test images.
- The datasets give no customer definition document. The Defect Cards, the document text and the reject examples were written for this project: for WM-811K from the public descriptions of the pattern classes, for Carinthia-S from the example figure on the dataset's description page and the measured defect sizes. They were written before any model output was seen.
- Models were run with Hugging Face transformers on 2 x T4 (16 GB) on Kaggle. No data or weights are stored outside Kaggle.

## 4. Results

### 4.1 Vision-only baselines (`experiments/phase1_baselines.py`)

Macro-F1 on the test split, frozen DINOv2-base with a linear head:

| Dataset | 1 example/class | 5 | 15 | 30 | all reference images |
|---|---|---|---|---|---|
| Carinthia-S | 0.745 | 0.812 | 0.849 | 0.899 | 0.985 |
| WM-811K | 0.382 | 0.548 | 0.640 | 0.677 | 0.850 |

Zero-shot CLIP and SigLIP on WM-811K scored 0.03 to 0.12 macro-F1, which is chance level for nine classes. This is the bar: with hundreds of labels per class a small trained model is very good; with a handful it is not.

### 4.2 Wafer maps: what each piece of context adds (`experiments/phase2_first_vlm.py`, `phase2b_render_sweep.py`, `agent_eval.py`)

![Wafer maps: accuracy as context is added](figures/wafer_ladder.png)

| Step | Test accuracy |
|---|---|
| Class names only, raw blue/yellow picture | 13.8 % |
| + Defect Cards, raw picture | 14.4 % |
| Class names only, cleaned picture | 31.0 % |
| + Defect Cards | 47.8 % |
| + 5 example images per class | 60.9 % |
| Shortlist of 3 + cards + examples | 60.0 % |
| Hybrid of VLM and DINOv2 probabilities | 66.2 % |
| DINOv2 nearest example, same 5 examples per class | 49.3 % |

- **The raw picture was the problem.** A diagnostic showed the model describes simple shapes correctly but answered "what share of the wafer is failing" correctly on only 28 % of wafer maps (three options). Float16 and bfloat16 weights gave the same result, so it is not a numerical fault.
- **Cleaning the picture fixed most of it.** On 268 calib images with the same cards: blue/yellow grid 16.0 %, red on grey 20.5 %, smoothed 31.3 %, isolated failing dies removed and smoothed 50.7 %. Showing two pictures of the wafer (32.8 %) and asking the model to describe before deciding (20.5 %, six times slower) both did worse.
- **Definitions add 17 points** once the model can see the pattern, and examples add another 13.
- Hardest classes for the best VLM arm: Donut (41 % recall), Loc (44 %), Edge-Loc (46 %).

### 4.3 SEM images: ablation (`experiments/agent_eval.py --dataset=carinthia_s`)

Five example images per class, 371 test images:

| Arm | Accuracy | Macro-F1 |
|---|---|---|
| D: DINOv2 nearest example (no VLM) | 94.9 % | 0.907 |
| V0: VLM, class names only | 78.2 % | 0.777 |
| V1: + Defect Cards | 79.0 % | 0.846 |
| E: class names + example images | 89.8 % | 0.890 |
| V2: cards + example images | 87.1 % | 0.897 |
| V3: V2 + an enlarged centre view of the query image | 80.9 % | 0.853 |
| **V4: shortlist of 2 + cards + examples (full agent)** | **97.8 %** | **0.963** |
| Hybrid of V4 and D | 98.1 % | 0.967 |

- The full agent is 2.9 points above the baseline. That is 11 of 371 images, so the lead is real but small.
- The VLM alone (V2) is below the baseline. The gain comes from combining the two: the shortlist removes classes the VLM confuses, and the VLM corrects the nearest-example mistakes.
- Cards do not raise accuracy here (78.2 % to 79.0 %); they raise macro-F1 because the rare "Large irregular defect" class goes from 25 % to 64 % recall while "Particle" drops. The class names in this dataset are self-explanatory, which leaves little for a definition to add.
- Adding an enlarged view of the query image hurt.

### 4.4 How many examples are needed (`experiments/multi_run.py --preset=sem_shots / wm_shots`)

![Accuracy by number of examples](figures/label_efficiency.png)

| Examples per class | SEM: agent | SEM: baseline | Wafer maps: agent | Wafer maps: baseline |
|---|---|---|---|---|
| 1 | 82.2 % | 76.3 % | 44.2 % | 33.5 % |
| 2 | 94.6 % | 93.5 % | 55.3 % | 39.0 % |
| 5 | 97.8 % | 94.9 % | 60.0 % | 49.3 % |
| 10 | 96.8 % | 96.2 % | 64.1 % | 54.5 % |

- On wafer maps the agent is 10 to 16 points ahead at every size, and the agent with 2 examples per class equals the baseline with 10.
- On SEM images the lead is clear at 1 example and within 1 to 3 points after that. With one example per class the VLM without shortlist (85.4 %) is better than with it (82.2 %), because a shortlist built from a single example is unreliable.

### 4.5 In which form to give definitions and examples (brief Task 4; `experiments/context_formats.py`)

![Accuracy by context form](figures/context_formats.png)

SEM images, all four classes offered, no shortlist, so only the context changes:

| Context | Accuracy | Macro-F1 | Seconds per image |
|---|---|---|---|
| Class names only | 80.1 % | 0.798 | 0.37 |
| Document text (prose) | 81.7 % | 0.815 | 0.70 |
| Defect Cards, hand-written | 77.1 % | 0.831 | 0.77 |
| Defect Cards written by the VLM from the pages | 79.2 % | 0.792 | 0.72 |
| Document pages given as pictures | 86.0 % | 0.884 | 3.76 |
| Cards + clean example images | 85.2 % | 0.879 | 1.15 |
| Cards + examples with red box and arrow | 76.0 % | 0.822 | 1.16 |
| **Cards + examples cropped to the defect** | **93.0 %** | **0.925** | 1.16 |
| Cards + examples + reject examples | 86.8 % | 0.875 | 1.53 |

- Example images carry most of the gain; text alone stays within about 3 points of class names.
- **Crop, do not annotate.** Examples cropped to the defect are 8 points better than clean examples; examples with a drawn box and arrow are 9 points worse. Customer documents usually contain arrows and boxes, so the practical rule is to use the annotation to locate the defect and then give the model a clean crop.
- **Cropped examples do not help the full agent** (`multi_run.py --preset=sem_crop`). Without a shortlist they again helped (91.9 % against 87.1 % with 5 examples per class; 86.3 % against 85.4 % with 1). With the shortlist they did worse than clean examples (95.7 % against 97.8 % with 5 examples; 79.8 % against 82.2 % with 1). The shortlist already removes most of the confusions that the crop resolves, so the default agent keeps clean examples.
- Giving whole document pages as pictures works (86.0 %) and needs no parsing, at five times the cost.
- Reject examples added 1.6 points, which is 6 images and not a reliable difference.
- **Learning from the document:** the VLM read four document pages and wrote four valid Defect Cards in 40 seconds. Labeling with these cards (79.2 %) is on par with the hand-written cards (77.1 %).

### 4.6 Model comparison (brief Task 1; `experiments/multi_run.py --preset=sem_models`)

SEM images, 5 examples per class, test accuracy:

| Model | License | Cards only | Cards + examples | Full agent | Seconds per image (full agent) |
|---|---|---|---|---|---|
| Qwen3.5-2B | Apache-2.0 | 68.2 % | 83.6 % | 95.7 % | 0.35 |
| **Qwen3.5-4B** | Apache-2.0 | 79.0 % | 87.1 % | **97.8 %** | 0.97 |
| InternVL3.5-4B | Apache-2.0 | 72.0 % | 88.7 % | 92.7 % | 1.19 |
| Qwen3.5-9B | Apache-2.0 | 77.9 % | 91.4 % | 97.8 % | 1.03 (one copy on two GPUs) |

- Qwen3.5-4B matches the 9B model inside the full agent and fits on one 16 GB GPU, so it is the default.
- The larger model sees better on its own (91.4 % against 87.1 % with cards and examples); the shortlist closes that gap.
- The 2B model inside the agent still reaches 95.7 % at a third of the time. InternVL3.5-4B in the full agent is below the baseline.
- Larger models (27B and above) were not tested; they do not fit on the free GPUs.

### 4.7 Confidence and human review (`experiments/analyze_confidence.py`)

Temperature scaling is fitted on `calib`; the review threshold is the confidence above which calib accuracy meets the target. Both are then applied unchanged to `test`.

| Dataset, arm | Calibration error before / after | Auto-labeled at 95 % target | Accuracy of auto-labeled |
|---|---|---|---|
| SEM, full agent | 0.051 / 0.017 | 100 % | 97.8 % |
| SEM, VLM cards + examples | 0.027 / 0.027 | 70 % | 94.6 % |
| SEM, 1 example per class, hybrid | 0.051 / 0.028 | 86 % | 94.7 % |
| Wafer maps, VLM cards + examples | 0.093 / 0.042 | 1 % | 80.0 % |
| Wafer maps, hybrid | 0.131 / 0.023 | 17 % | 93.3 % |

- On SEM images the confidence is usable: it is close to the true accuracy and the review threshold holds on the test set.
- On wafer maps it is not yet usable for automatic labeling. At a 90 % target the hybrid auto-labels 31 % of images at 88.8 % accuracy, so the target is missed, and at 95 % only 17 % pass.
- Arms that use a shortlist are over-confident on wafer maps (stated 84 %, actual 60 %) and one temperature does not repair it (error 0.238 to 0.222), because classes outside the shortlist get probability zero.

### 4.8 Explanations

- Format: 271 of 271 explanations in the full runs parsed as valid JSON with the required fields (207 on wafer maps, 64 on SEM images including the pipeline check and the demo).
- Self-check: the explanation step re-checks the chosen class against its criteria. On SEM images it marked a criterion "not met" for the 1 wrong label and for 1 of 39 correct ones. On wafer maps it did so for 26 % of 35 wrong labels and 9 % of 55 correct ones. The signal points the right way but is too weak to rely on.
- Not done: nobody has checked whether the explanations describe what is really in the image. In Phase 2 the model described a nearly fully failing wafer as "a cluster in one quadrant", so fluent but wrong explanations do occur.

### 4.9 Multi-label (`experiments/multilabel.py`)

MixedWM38, 600 test wafers balanced over 0, 1, 2 and 3-or-more patterns. The labeler asks one yes/no question per class.

| Method | Micro-F1 | Macro-F1 | All labels of a wafer correct |
|---|---|---|---|
| VLM, class name only | 0.382 | 0.376 | 0.0 % |
| VLM, with Defect Card criteria | 0.445 | 0.409 | 0.7 % |
| DINOv2 + logistic regression, 40 labeled wafers | 0.631 | 0.685 | 36.7 % |
| DINOv2 + logistic regression, 300 labeled wafers | 0.780 | 0.837 | 49.5 % |

Multi-label mode works mechanically (per-class confidence, several classes in the JSON) but its accuracy on mixed wafer maps is far below a small trained model, and it needs eight model calls per image (about 3 s). It is not usable for this data in its current form.

## 5. Strengths

- Useful from the first example image: with 1 to 2 examples per class it is ahead of the vision-only baseline on both datasets.
- New classes need no training: a class is added by writing a card and giving an example.
- Every label comes with a logit-based confidence, alternatives, a criterion-by-criterion check and a review flag, in JSON.
- Runs on a single 16 GB GPU with an Apache-2.0 model; the 2B model is three times faster for a 2-point loss.
- The same code ran four VLMs and three datasets without changes.

## 6. Failure cases and limits

| Observation | Evidence |
|---|---|
| Fine dot-grid images are not read correctly without preprocessing | raw wafer maps: 13.8 % |
| Still far behind a trained model when labels are plentiful | wafer maps 61 to 66 % against 84 % with 300 labels per class |
| Multi-label on overlapping patterns fails | micro-F1 0.445 against 0.631 |
| Drawn annotations on example images mislead the model | 76.0 % against 85.2 % clean |
| A second view of the query image and "describe first" both hurt | SEM 80.9 % against 87.1 %; wafer maps 20.5 % against 31.3 % |
| Written definitions alone gave no accuracy gain on SEM images | 79.0 % against 78.2 % |
| Confidence on wafer maps is over-confident, worst with a shortlist | stated 84 %, actual 60 % |
| Explanations are slow and unaudited | about 22 s each on a T4; no human check |

Limits of the evaluation itself:

- The SEM benchmark has four scored classes and the baseline is already at 95 %; the Scratch class has 16 test images. Differences of a few points on 371 images are a handful of images.
- Carinthia-S has no lot information, so near-duplicate images may sit in both `ref` and `test`.
- Definitions were written by the project, not by a customer, and not by a process engineer.
- One run per configuration; no repeated seeds for the VLM arms.
- Metadata and engineer notes are supported by the pipeline and appear in the output, but the public datasets have no real metadata, so their effect was not measured.
- Part of MixedWM38 was generated with a GAN by its authors.

## 7. Recommendations for future work

1. **Test on a real customer definition document and real images**, run on company hardware. This is the largest open question: public class names are self-explanatory, customer classes often are not, and that is where written definitions should matter most.
2. **Use the agent as a bootstrap labeler, not as the final classifier.** Start a new product or customer with 1 to 5 examples per class and the definition document, auto-label the confident part, send the rest to engineers, and train the vision model on the result once a few dozen labels per class exist. The hybrid was the best arm in every wafer-map run and at 1 example per class on SEM images.
3. **Standardise how examples enter the system:** crop to the defect, keep annotations out of the picture, and give at most one or two examples per class.
4. **Treat image preparation as part of the method.** For each new image type, first check on a small set what the model can actually perceive.
5. **Human audit of explanations** on about 100 images by a process engineer, before any explanation is shown to a customer.
6. **Calibrate per deployment and per arm**, and fix the shortlist over-confidence (for example by keeping a small probability for classes outside the shortlist).
7. **Try a larger model** (27B class) on rented or company GPUs for wafer maps and multi-label, and LoRA fine-tuning once labels exist; prior work reports 94 to 97 % on wafer maps after fine-tuning.
8. **Not built, from the original plan:** learning from engineer corrections (proposed card edits) and an automatic audit of ambiguous definitions.

## 8. Reproducing

```
pytest -q tests
python tools/kaggle_run.py experiments/agent_eval.py --name specagent-sem-agent --out results/sem_agent --script-args="--dataset=carinthia_s"
python experiments/analyze_confidence.py results/sem_agent
python experiments/make_figures.py
```

Demo notebook (private, on Kaggle): `demo/demo.py`, pushed with `python tools/kaggle_notebook.py demo/demo.py --name specagent-demo`.

<!-- step-15-final-evaluation -->

## Step 15 final Kaggle evaluation

Qwen3.5-4B evaluated 39 class-balanced test-split cases in a single Kaggle job. The configuration used five references per class, fixed shortlists, a candidate confidence floor of 0.85, and a novelty threshold fitted separately for each dataset on its calibration split. Wafer maps used cluster colors and unordered rules.

| Dataset | Candidate accuracy | Reviewed | Auto-accepted accuracy | Wrong accepts |
|---|---:|---:|---:|---:|
| carinthia_s | 10/12 | 12/12 | — | 0 |
| wm811k | 16/27 | 22/27 | 4/5 | 1 |

Every unverified SEM image was routed to review. Because the evaluation is small and class-balanced, the results describe this sample. Accepted accuracy is undefined for any dataset with zero accepts.

Script elapsed time: 800.8 seconds. Counts were recomputed from case records, and reference, calibration, and test IDs were checked for overlap.

## WM-811K raw-grid geometry experiment

Kaggle CPU evaluated an Extra Trees classifier on numerical features from the native die grid. The inputs describe failure density by radius and distance to the wafer boundary, the distribution across sectors, connected-component size, and component elongation. Training used reference lots. Minimum leaf size was selected by macro-F1 on calibration lots. The held-out lot split contained exactly the same 1,614 wafer IDs as the earlier Qwen experiment.

| Configuration | Labeled training examples | Test accuracy | Macro-F1 |
|---|---:|---:|---:|
| Qwen + cards + examples | 5 per class | 60.9% | 59.9% |
| Qwen hard shortlist + cards + examples | 5 per class | 60.0% | 61.1% |
| Qwen/DINOv2 soft fusion, calibration-selected weight | 5 per class | 65.9% | 66.7% |
| Raw-grid geometry head | 5 per class | 69.1% | 69.2% |
| Raw-grid geometry head | 50 per class | 78.9% | 78.9% |
| Raw-grid geometry head | 2,465 total | 86.2% | 87.0% |

The five-shot methods use the same label budget and held-out IDs. The geometry head sampled its own reference examples. The larger reference fit recovered 165/200 Edge-Loc and 168/200 Scratch cases, compared with 47/200 and 77/200 from the hard shortlist. Loc remained difficult at 117/200. The prototype measures candidate labels and has yet to be evaluated for auto-accept or review routing. Its angular density features can vary under rotation.

A wafer-specific geometry head can provide an independent candidate and measured evidence to the orchestrator. The next comparison should measure geometry-only against geometry plus Qwen with soft fusion, then calibrate the review gate on calibration lots and report accuracy against coverage.

## WM-811K orchestrated geometry and Qwen fusion

Kaggle CPU replayed the saved Qwen V2 full-class scores for the same 825 calibration and 1,614 test maps. The optional wafer candidate path used numerical geometry scores alone or a weighted average of geometry and Qwen scores. Reference, calibration, and test lots were disjoint. Fusion weight maximized calibration macro-F1. For each arm the review threshold maximized calibration acceptance coverage subject to at least 95% accepted accuracy and 30 accepted calibration cases. Thresholds stayed fixed for test.

| Arm | Qwen weight | Candidate accuracy | Review coverage | Auto-accepted accuracy | Wrong accepts |
|---|---:|---:|---:|---:|---:|
| 5/class geometry | 0% | 69.14% | 69.70% (1,125/1,614) | 95.30% (466/489) | 23 |
| 5/class fusion | 10% | 72.49% | 65.74% (1,061/1,614) | 93.31% (516/553) | 37 |
| Full reference geometry | 0% | 86.25% | 25.28% (408/1,614) | 94.86% (1,144/1,206) | 62 |
| Full reference fusion | 5% | 86.68% | 25.84% (417/1,614) | 95.32% (1,141/1,197) | 56 |

The measured test result favors geometry-only at the five-per-class budget when the accepted-accuracy target is 95%. With 2,465 reference labels, fusion met that target while sending 417 maps to review. Qwen scores came from the prior V2 run. The CPU experiment measured score fusion and routing using those scores. All case counts and decisions were verified against the fixed split manifest.

## WM-811K Loc features and class-wise review

The CPU replay used the same 2,465 reference, 825 calibration, and 1,614 test maps. The expanded geometry head measured dense failure neighborhoods at three scales, including cluster offset, edge clearance, and shape. Qwen weight maximized macro-F1 on calibration. The class-wise gate selected the lowest confidence cutoff reaching 95% accepted accuracy with at least 15 accepted calibration examples for each predicted class. A class with no qualifying cutoff defaults to review.

| Features and gate | Candidate accuracy | Review coverage | Accepted accuracy | Wrong accepts |
|---|---:|---:|---:|---:|
| Previous geometry, global | 86.68% | 25.84% (417) | 95.32% (1,141/1,197) | 56 |
| Previous geometry, class-wise | 86.68% | 26.15% (422) | 94.71% (1,129/1,192) | 63 |
| Loc features, global | 89.47% | 17.29% (279) | 94.46% (1,261/1,335) | 74 |
| Loc features, class-wise | 89.47% | 17.91% (289) | 95.02% (1,259/1,325) | 66 |

Loc recall rose from 119/200 to 139/200 and precision from 119/147 to 139/161. Loc-to-Edge-Loc and Loc-to-Donut errors fell from 18 to 12 and from 17 to 11. The feature and fusion configuration selected a 20% Qwen weight, up from 5% with the previous feature set, so the gain reflects both changes. Macro-F1 rose from 87.45% to 89.88%.

The updated class-wise gate reduced review by 128 maps, correctly auto-accepted 118 additional maps, and made 10 additional wrong auto-accepts. The held-out aggregate exceeded the 95% target by about 0.02 percentage points. Predicted-class precision among auto-accepts was 177/197 for none and 99/105 for Loc. Class-wise calibration did not guarantee class-wise accuracy on test. This test split has been used for earlier comparisons and covers one benchmark dataset. These results establish benchmark performance for wafer maps. SEM retains its separate review behavior and evaluation.

## Fresh WM-811K lots with stricter none and Loc review gates

The Kaggle CPU run used the Loc-aware geometry classifier. Fresh lots had no overlap with any lot in the existing reference, calibration, or test manifests. The deterministic sample capped each available truth class at 300 maps and selected 1,898 maps from 1,578 lots. Seven classes were represented. Donut and Near-full had no eligible ground-truth maps in the unused-lot pool. Earlier Qwen scores covered the old split only, so both arms used geometry scores.

Both policies were frozen on 825 calibration maps before scoring the fresh holdout. The baseline targeted 95% precision per predicted class. The targeted policy raised the calibration goal to 99% for none and Loc, moving their thresholds from 0.470 to 0.7033 and from 0.480 to 0.540, respectively. Other thresholds stayed fixed.

| Fresh-lot result | Baseline gate | Stricter none and Loc gate |
|---|---:|---:|
| Candidate accuracy | 87.88% (1,668/1,898) | 87.88% (1,668/1,898) |
| Auto-accepted accuracy | 94.82% (1,463/1,543) | 95.92% (1,362/1,420) |
| Sent to review | 18.70% (355/1,898) | 25.18% (478/1,898) |
| Wrong auto-accepts | 80 | 58 |
| Wrong auto-accepts predicted none | 19/278 | 2/189 |
| Wrong auto-accepts predicted Loc | 14/185 | 9/151 |

The stricter gate sent 123 additional maps to review, including 22 incorrect candidates and 101 correct candidates. Aggregate accepted accuracy exceeded 95% on the fresh sample. Accepted Loc precision was 94.04% (142/151), so the per-class target did not hold for Loc. Counts and routes were recomputed from 5,446 case records against the fixed manifests.

## Independent Loc gate confirmation

A second Kaggle CPU run excluded all original reference, calibration and test lots and all lots in the first fresh holdout. The remaining lots were partitioned before scoring into 2,164 new calibration lots (3,268 maps) and 1,105 separate holdout lots (1,543 maps). The rest of the geometry-only policy was unchanged. For Loc the calibration rule kept the lowest threshold at or above the existing 0.540 with at least 50 accepted cases and a one-sided 95% Wilson screening bound of at least 95% on calibration precision. The existing 0.540 cutoff qualified, so tuning left the policy unchanged.

On the second holdout the pipeline auto-accepted 1,129 maps, of which 1,076 were correct (95.31%). It sent 414 maps to review (26.83%). For accepted Loc predictions, 149/152 were correct (98.03%). The previous and calibrated policies produced identical decisions on this holdout. The difference from the earlier 94.04% Loc accepted precision reflects the change in evaluation lots. Six ground-truth classes were represented on this holdout. The CPU run used geometry scores without fresh Qwen inference.

## Reducing wafer review on a third fresh holdout

The geometry-only Kaggle CPU experiment excluded every lot used by previous reference, calibration and test cohorts. The final sample contained 795 maps from 722 previously unused lots. It contained 300 none, 300 Edge-Loc, 140 Loc, 50 Center and five Edge-Ring maps. The calibration optimizer maximized accepted count subject to a pooled calibration accuracy target of 96% or 97%. Both policies kept Loc at 0.540. Cutoffs were fixed before scoring the fresh holdout.

| Policy | Reviewed | Overall auto-accept accuracy | Loc auto-accept accuracy |
|---|---:|---:|---:|
| Previous gate | 233/795 (29.31%) | 537/562 (95.55%) | 80/82 (97.56%) |
| Optimized at 96% calibration target | 134/795 (16.86%) | 646/661 (97.73%) | 80/82 (97.56%) |
| Optimized at 97% calibration target | 164/795 (20.63%) | 619/631 (98.10%) | 80/82 (97.56%) |

The higher-coverage policy sent 99 fewer maps to review and reduced wrong auto-accepts from 25 to 15 on the paired holdout. These results cover the sample's five truth classes. The optimized policies sent predicted Donut, Near-full and Random directly to review. The model and the Loc cutoff stayed fixed, so the review gains came from gate changes for other predicted classes.

## Frozen wafer policy audit across available classes

Kaggle CPU replayed the exact optimized_96 cutoffs without retuning. After excluding previously used lots, only Edge-Loc and none remained among labeled WM-811K rows. The fresh cohort sampled 290 Edge-Loc and 300 none maps from 542 unused lots. The historical audit used the original 1,614-map, nine-class test split. Case IDs, routes and metrics were independently verified against each cohort manifest.

| Cohort | Auto-accept accuracy | Accepted Loc precision | Review coverage |
|---|---:|---:|---:|
| Fresh, two truth classes | 97.50% (508/521) | 0/4, all false positives | 11.69% (69/590) |
| Historical, nine truth classes | 95.36% (884/927) | 97.03% (98/101) | 42.57% (687/1,614) |

Fresh Loc recall cannot be measured because the cohort had no ground-truth Loc cases. The four accepted Loc predictions were false positives. The historical audit passed both aggregate accuracy thresholds on that cohort, with a substantially higher review rate than on the earlier five-class sample.

| Ground-truth class | Historical reviewed / total | Fresh reviewed / total |
|---|---:|---:|
| Center | 19/200 | — |
| Donut | 166/167 | — |
| Edge-Loc | 46/200 | 38/290 |
| Edge-Ring | 6/200 | — |
| Loc | 86/200 | — |
| Near-full | 47/47 | — |
| Random | 199/200 | — |
| Scratch | 103/200 | — |
| none | 15/200 | 31/300 |

## Nine-class gates and Loc false-accept replay

The CPU audit enabled Donut, Near-full and Random auto-acceptance above their respective confidence cutoffs of 0.697, 0.863 and 0.683. These were selected using a 98% calibration precision target. The first updated Loc gate left all four known false accepts on the two-class stress cohort. A more conservative calibration-only search selected a Loc score of at least 0.65 and a top-vs-runner-up margin of at least 0.55, with zero calibration errors across 183 accepted Loc predictions. The second Kaggle CPU job replayed the gate against the saved geometry scores.

On the original 1,614-map nine-class split, reviews fell from 687 (42.57%) to 429 (26.58%). Auto-accept accuracy was 1,138/1,185 (96.03%) and accepted Loc precision was 48/48, compared with 98/101 for the previous gate. Overall wrong accepts increased from 43 to 47 as coverage increased. On the previously evaluated 590-map Edge-Loc and none stress cohort, the new policy sent all four known false Loc accepts to review, with no Loc predictions auto-accepted. These are repeat evaluations on known cohorts.

| Ground-truth class | Previous reviewed | Updated reviewed |
|---|---:|---:|
| Center | 19/200 | 19/200 |
| Donut | 166/167 | 58/167 |
| Edge-Loc | 46/200 | 44/200 |
| Edge-Ring | 6/200 | 6/200 |
| Loc | 86/200 | 133/200 |
| Near-full | 47/47 | 8/47 |
| Random | 199/200 | 40/200 |
| Scratch | 103/200 | 104/200 |
| none | 15/200 | 17/200 |

## Selective Loc verifier

A separate binary gradient-boosted classifier was trained on the existing reference lots using raw wafer geometry features. The orchestrator calls it for Loc candidates deferred by the configured confidence or margin gate. The verifier cutoff of 0.9291 was selected on 425 deferred candidates across the calibration cohorts. It recovered 138 correct and one incorrect case there, meeting the 99% calibration target.

On the original nine-class benchmark (1,614 maps), the verifier recovered 28 correct Loc decisions and added zero wrong accepts. Reviews fell from 429 to 401 (24.85%). Accepted Loc precision was 76/76 and overall accepted accuracy was 1,166/1,213 (96.13%). On the previously evaluated two-class stress cohort, it also reopened three false Loc accepts. The verifier is opt-in and the conservative gate remains the default. The stress result blocks treating the historical coverage gain as evidence that the verifier is ready for unfamiliar lots.

## WM-811K scratch ridge and strip check

The fixed 1,614-map lot-disjoint Kaggle CPU comparison augmented the geometry features with a directional Gaussian ridge response and a strip contrast check around the strongest seeds. Classifier hyperparameters and Scratch operating thresholds were selected on calibration lots. The fixed-threshold geometry arm detected 190/200 Scratch maps with 85/1,414 false positives. Geometry plus ridge detected 194/200 with 88/1,414 false positives. At the same retrospective test budget of 85 false positives (6.01%), geometry plus ridge retained 194 detections, a gain of four Scratch maps and two percentage points of recall. This matched-budget calculation describes the test ROC and does not set a deployment cutoff.

Nine-class candidate accuracy rose from 1,454/1,614 (90.09%) to 1,457/1,614 (90.27%). Scratch average precision rose from 91.33% to 94.81%. CPU feature extraction plus batched classifier inference averaged 5.32 versus 11.42 ms per map. The scope excludes training, I/O, orchestrator and manual review time. In a synthetic check the probe detected a fragmented line both before and after 90-degree rotation, with different response magnitudes. The benchmark uses the previously evaluated WM-811K test split.

## Scratch ridge hysteresis

An optional hysteresis branch retains weak ridge pixels connected to a strong seed and supplements the existing ridge and strip measurements with connected-component features. Kaggle CPU compared the same reference, calibration and 1,614 test maps. The original ridge predictions matched the prior run case by case.

With both operating cutoffs frozen from calibration, the ridge baseline detected 194/200 Scratch maps with 88 false alarms and the hysteresis model detected 190/200 with 67 false alarms. At the same retrospective budget of 88 false positives, ridge detected 194 Scratch maps and hysteresis detected 193. Nine-class candidate accuracy changed from 90.27% (1,457/1,614) to 89.41% (1,443/1,614). Feature extraction plus batched inference averaged 9.64 versus 11.05 ms per wafer in the same run. Hysteresis remains an opt-in experiment. The strict review policy was not evaluated with this feature set.

### Hysteresis diagnostic and ratio sweep

In the original 0.35 ratio run, true Donut top-label accuracy fell from 158/167 to 147/167. Twelve previously correct Donut maps flipped to Random. Newly false Scratch top labels were one Loc and two none maps. Edge-Loc and Edge-Ring supplied zero new false Scratch labels. This shows changed class decisions after refitting and does not establish that connected blobs caused them. Tests confirm that hysteresis preserves all original ridge features and that off-wafer cells cannot enter the connected mask on a synthetic circular wafer. Real defects within the wafer edge can still produce ridge responses.

On the same 1,614-map CPU test split, ridge alone detected 194 Scratch cases with 88 false alarms at the calibration cutoff. Hysteresis ratios 0.60 and 0.70 detected 193 with 79 false alarms and 196 with 81, respectively. At 88 retrospective false alarms both ratios detected 196. Calibration selected 0.70 by macro-F1 after a tie on detected Scratch count. Nine-class candidate accuracy was 90.27% for ridge alone, 90.02% at 0.60 and 89.78% at 0.70. The current default remains ridge without hysteresis.
## Gated Scratch verifier, hard negatives and five-fold check

The nine-class model stayed on the frozen geometry-plus-ridge features. Hysteresis 0.70 features were supplied only to a separate binary Scratch verifier. The verifier used extra weight for hard non-Scratch negatives from Loc, Edge-Loc, Random and none. It was gated to main predictions in those four classes, with a radial ring guard for Donut-like maps. Thresholds were selected inside each training fold.

The first five-fold calibration rule required each fold to keep at least 95% overall accuracy and therefore selected no overrides. Relaxing that constraint to the calibrated false-Scratch budget produced an average 44 overrides per fold, Scratch recall of 94.83%, but 45.8 false Scratch labels per fold and only 87.23% overall accuracy. Donut-to-Scratch errors averaged two per fold. The verifier therefore improves Scratch sensitivity while damaging the nine-class decision boundary on unseen folds. It remains disabled by default. The frozen ridge system remains the current production candidate at 90.27% nine-class accuracy on the fixed test split.
## Targeted Loc review experiment

An additive possible-Loc checker evaluated frozen strict-policy case records for Center, Donut, Scratch and Edge-Loc predictions that the pipeline had auto-accepted. Its score used local failure density, offset from wafer center, ring share and cluster elongation. The rule required at least three true Loc flags and at least 50% flag precision on 825 calibration maps. Of 307 eligible calibration cases, only 10 were true Loc. The best cutoff that caught at least three Loc caught four among 88 flags (4.55% precision); no cutoff reached 50% precision. The checker therefore selected no cutoff. On the saved 1,614-map test split it added zero reviews, recovered zero Loc maps, and preserved all 1,185 auto-accepted decisions and their 1,138 correct labels. This experiment does not establish a Loc gain; the checker remains disabled. The local test suite passed 50/50 tests.

## Calibration-only pairwise Loc review fallback

The exact baseline checkpoint is unavailable, so the fallback trained only a separate binary Loc checker on 825 calibration maps and used five-fold, lot-grouped out-of-fold scores to select its review cutoff. The frozen baseline case file came from the geometry-only Loc stress replay, not the later geometry-plus-ridge candidate experiment. The checker used existing nine-class scores and geometry features, and evaluated only auto-accepted Center, Edge-Loc, Donut, Scratch or none predictions. No baseline model or label was changed. The calibration policy required at least three rescued Loc errors, at least 20% precision among extra reviews, at most 5% extra reviews and at least 95% accepted accuracy. It selected 0.3406, catching 6 Loc errors among 17 extra calibration reviews.

On the saved 1,614-map historical test, the fixed cutoff caught 6 of 19 eligible misaccepted Loc maps and sent 20 correct non-Loc decisions to review. Review count rose from 429 to 455 (26.58% to 28.19%). Accepted accuracy rose from 1,138/1,185 (96.03%) to 1,118/1,159 (96.46%). Nine-class candidate accuracy stayed 1,454/1,614 (90.09%) because this is review routing, not label correction. Four rescued Loc maps were predicted Edge-Loc, one Center and one Scratch. The original baseline labels and routes matched the saved records for all 1,614 cases. Feature extraction averaged 5.58 ms per wafer; the reported 0.80 ms per wafer checker timing includes fitting and inference divided by test size, so it is not a pure deployment latency estimate. This is a repeat evaluation on the historical test and has less checker training data than the intended train-split approach; it is an opt-in experiment, not evidence of accuracy on fresh lots.

## Geometry plus ridge under the strict review policy

The geometry-plus-ridge candidate was rerun on Kaggle CPU with the frozen strict class thresholds used by the geometry policy. The ridge features were trained on reference lots, model selection used calibration lots, and the 1,614-map test split was untouched until the final score. Candidate labels improved from 1,454/1,614 (90.09%) for the geometry stress baseline to 1,457/1,614 (90.27%). Macro-F1 was 0.9070. Class recalls were Center 97.0%, Donut 94.61%, Edge-Loc 90.0%, Edge-Ring 96.0%, Loc 70.5%, Near-full 100%, Random 92.0%, Scratch 86.0%, and none 94.5%.

With the frozen strict thresholds, ridge auto-accepted 938 maps at 95.31% accepted accuracy and reviewed 676 maps (41.88%). The geometry stress baseline auto-accepted 1,185 maps at 96.03% and reviewed 429 (26.58%). Therefore ridge is the best candidate-label model, but it is not the best coverage policy under the old thresholds. The ridge run confirms the earlier 90.27% result and supplies the previously missing strict-policy numbers. It is accepted as the current model candidate for further calibration; the old geometry policy remains the operational default until ridge-specific thresholds are calibrated and validated on fresh lots.
