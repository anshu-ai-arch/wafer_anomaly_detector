# Raising small-VLM accuracy on wafer map patterns with few labels, and validating on private data

Reading-depth tags used below: **[abstract]** = I read the arXiv/Zenodo abstract page; **[full]** = I read the full HTML text or page; **[README]** = I read the repository README; **[snippet]** = I only saw a search-result summary and did not open the source. Numbers across papers use different class subsets, splits and metrics and are NOT directly comparable with our 9-class 61 % / 66 % / 84 % figures.

## 1. Few-shot LoRA/QLoRA fine-tuning of small VLMs (2B-9B) on a 16 GB T4, and reported wafer-map results

### Takeaway
The only measured, like-for-like evidence found is a GitHub project that LoRA-tunes Qwen3.5-0.8B on about 790 WM-811K maps and goes from 13.5 % to 70.3 % on an unseen-lot holdout, while a DINOv3 linear probe (83.75 % validation) and DINOv3 + LoRA (86.9 % validation, 76-80 % holdout) on the same data still beat it. Fine-tuning will very likely lift our VLM well above 61 %, but nothing found shows a fine-tuned small VLM beating a vision-encoder probe on wafer maps at equal labels.

### Cited Findings
- waferVLM [README]: Qwen3.5-0.8B, LoRA on language-side projections only, vision tower frozen, loss on the answer only; WM-811K 8 defect classes (`none` excluded), whole-lot splits, 790 train / 160 val / 160 test, plus a 148-map unseen-lot holdout. Original model: 13.51 % accuracy, macro-F1 0.03 on the holdout. Adapter (seed 17, step 250): 70.27 % / macro-F1 0.71 on holdout, 78.1 % on validation. Two other seeds scored lower at the same step, so checkpoint choice is not robust. — [waferVLM](https://github.com/jasonjiang8866/waferVLM)
- Same repo, vision-only comparison on the same data: DINOv3 ViT linear probe 83.75 % validation; DINOv3 with Q/V LoRA + linear head 86.9 % validation and 76.4-79.7 % on the unseen-lot holdout over three seeds; LoRA beat the linear probe in all three seeds, but only one seed's holdout gain had a confidence interval excluding zero. `Loc` was the hardest class (45-55 % recall). — [waferVLM](https://github.com/jasonjiang8866/waferVLM)
- Same repo, memory and speed: one training smoke test of the 0.8B model peaked at about 2.1 GiB of training allocation; about 13 s per optimizer step in diagnostic runs at effective batch size 8; whole project used about 492 cloud GPU-minutes (RTX 4090/5090-class GPUs, not T4). — [waferVLM](https://github.com/jasonjiang8866/waferVLM)
- Memory on our exact hardware class [snippet]: a 2026 shared-task paper fine-tunes Qwen2.5-VL-7B in 4-bit NF4 with frozen vision layers (about 20 M trainable of 8.3 B parameters) and reports it fits on two 16 GB T4s; the authors froze the vision tower partly because vision backpropagation exceeded the dual-T4 budget, and they cap visual tokens (about one token per 28x28 pixels). — [HALDETECT, arXiv 2609.11236](https://arxiv.org/pdf/2609.11236)
- Google's official Gemma vision QLoRA guide [full]: Gemma 4 E2B-it, 4-bit NF4 + double quantization, LoRA rank 16 / alpha 32 on q,k,v,o,gate,up,down projections, vision tower frozen, 560 vision tokens, batch 2 x 4 accumulation, 3 epochs, lr 2e-4; 800 training examples; 300 steps took about 24 min. It states "at least 16 GB of VRAM for E2B and E4B" and requires a bfloat16-capable GPU (lists L4, A100, H100, RTX 30/40/50; T4 is not listed). Notes that unfreezing the vision encoder may help on unseen domains. — [Gemma vision QLoRA guide](https://gemma.ai/tuning/vision-qlora/)
- Few-shot LoRA on a 3B VLM for industrial images [abstract]: with only 18-30 labeled images per task (four industrial classification tasks), training the 3B model on answer-conditioned reasoning text written by a frontier VLM beat direct label-only fine-tuning in all 16 seed-task combinations by a mean +1.7 to +4.4 points; reasoning generated WITHOUT knowing the right answer hurt by 17.8 points. The search summary names the model as Qwen2.5-VL-3B, BF16, LoRA rank 16 [snippet]. — [arXiv 2607.10666](https://arxiv.org/abs/2607.10666)
- NVIDIA vendor blog, Dec 2025 [full]: fine-tuning the Cosmos Reason VLM (linked model is a 7B variant) on WM-811K raises wafer-map classification "from zero-shot levels to over 96 %"; no training-set size, split, class set or hardware is given. — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/)
- WaferSAGE [abstract]: a 4B Qwen3-VL model trained with synthetic VQA pairs and rubric-guided reinforcement learning for wafer defect ANALYSIS text; reports an LLM-judge score of 6.493 vs 7.149 for Gemini-3-Flash; no classification accuracy in the abstract. — [arXiv 2604.27629](https://arxiv.org/abs/2604.27629)
- SemiFA [abstract]: its classifier is DINOv2-based (92.1 % accuracy, macro-F1 0.917 on 140 validation images, 9 classes, images from synthesis + WM-811K + MixedWM38); the VLM (LLaVA-1.6) only writes the description. — [arXiv 2604.13236](https://arxiv.org/abs/2604.13236)
- Why generative VLMs classify badly [snippet of NeurIPS 2024 paper]: the information needed is present in the VLM's latent space but only becomes usable with enough classification training data; fine-tuning with a text-generation objective works about as well as cross-entropy. — [Zhang et al., NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/5c7024041be305c94d7311cfcc53d93e-Paper-Conference.pdf)
- Ready-made training code with LoRA/QLoRA and a classification script for Qwen-VL models [snippet]. — [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune)

### Inferences
- A 4B model in 4-bit on one T4 is plausible given that a 7B model fits on two T4s with the vision tower frozen, but nobody was found reporting it; T4 lacks native bfloat16, so expect fp16 and possible NaN issues (the Gemma guide's hardware list implies this). Treat memory as something to measure in the first session.
- Budget estimate from the reported figures: around 100 labels per class (790 images, 8 classes) and a few hundred optimizer steps were enough for +57 points on a 0.8B model; at 13 s/step on a much faster GPU, a 4B model on T4 could be several times slower, still inside one 12-hour session for a few hundred steps.
- Practical pitfalls directly evidenced: seed/checkpoint instability (waferVLM), frozen vision tower as the default because of memory (HALDETECT, Gemma guide), and harmful rationales when they are not answer-conditioned (2607.10666). Because rendering was worth 35 points for us, the frozen vision tower may be the limiting factor; vision-side LoRA is what helped DINOv3 in waferVLM.
- If the goal is a number, vision-encoder LoRA is the stronger evidence-backed route; if the goal is a VLM that explains, fine-tune the VLM on answer-conditioned explanations and keep the encoder probe as the decision-maker or prior.

### Gaps
- No peer-reviewed 2025-2026 paper was found that LoRA-tunes a 2B-9B VLM on WM-811K or MixedWM38 and reports accuracy versus label count. No results found at all for InternVL, PaliGemma, Florence-2 or SmolVLM on wafer maps.
- No source measured catastrophic forgetting of instruction-following after few-shot LoRA in this setting.
- Peak VRAM and time per step for Qwen3.5-4B QLoRA on a T4 were not found.

## 2. Cheaper alternatives to LoRA: probes on VLM hidden states, prompt tuning, Tip-Adapter-style adapters on DINOv2/SigLIP

### Takeaway
Evidence says the VLM's hidden states already hold classification information that its text output fails to express, so a linear head on those states is a cheap, well-founded step; cache-style adapters (Tip-Adapter) beat linear probes mainly below about 8 shots. No head-to-head against in-context examples on wafer maps was found.

### Cited Findings
- A linear classifier on frozen last-layer features of LLaVA-1.5-7B reached 77.1 % on ImageNet versus 85.2 % for its own CLIP-L encoder [snippet of a third-party review], so the probe on the LLM side recovers most but not all of the encoder's information. — [Liner review of Zhang et al.](https://liner.com/review/why-are-visuallygrounded-language-models-bad-at-image-classification)
- "VLMs are blind" follow-up [snippet]: linear probes on LLaVA and Phi-3.5 internal features exceeded 99 % on simple geometric tasks the models fail when answering in text, i.e. the decoding step is the weak link. — [arXiv 2407.06581](https://www.alphaxiv.org/abs/2407.06581)
- Tip-Adapter reference numbers on ImageNet with CLIP [snippet of paper table]: training-free Tip-Adapter 60.70 % at 1 shot and 62.03 % at 16 shots; CoOp 47.62 % at 1 shot, 62.95 % at 16; linear-probe CLIP 22.17 % at 1 shot, 56.13 % at 16. — [Tip-Adapter, arXiv 2111.03930](https://arxiv.org/pdf/2111.03930)
- CLIP-Adapter-style methods have been tested on DINOv2 backbones and reported to work, with an ensemble variant ("Soup-Adapter") proposed [snippet]. — [arXiv 2507.05807](https://arxiv.org/html/2507.05807v1)
- A calibrated yes/no pipeline that reads the "yes" probability from answer-token logits and then fits calibration or a small logistic-regression head on the hidden state [snippet]. — [preprints.org 202610.0848](https://www.preprints.org/manuscript/202610.0848)
- Post-hoc Platt scaling reduced calibration error more reliably than prompting tricks such as chain-of-thought in medical VQA [snippet]. — [arXiv 2604.02543](https://arxiv.org/html/2604.02543v1)

### Inferences
- Our own data point (DINOv2 probe 84 % at 300/class vs. VLM 61 % with 5/class) is consistent with the literature pattern: at 1-5 shots use a nearest-example/cache model (which is what our DINOv2 fusion already is), and switch to a trained linear head from about 8-16 shots per class upward.
- Cheapest next experiment: extract Qwen3.5-4B last-token (or mean image-token) hidden states for the labeled wafers, fit logistic regression, and compare with DINOv2 at equal labels. This needs forward passes only (no training memory), and the head can be mixed with the generated answer as we already do with DINOv2.
- Prompt tuning (CoOp) is the weakest option at 1 shot per the Tip-Adapter table and needs a text-aligned encoder; it does not apply to DINOv2 directly.

### Gaps
- No study found comparing in-context examples vs. hidden-state probe vs. LoRA for the same small VLM at 1-16 shots. A PCB few-shot foundation-model paper (PMC12653441) looked relevant but the page was blocked by a browser check.
- No numbers found for Tip-Adapter on DINOv2/SigLIP 2 features for wafer maps.

## 3. Wafer-map-specific preprocessing and features; computed features as text

### Takeaway
The strongest new evidence is that marking the largest connected components in colour and giving ordered written rules took a frozen GPT-4o from 43.7 % to 81.3 % on WM-811K (six classes), which matches our own finding that rendering dominates. Giving the map purely as text performed much worse than the image in the one small pilot found.

### Cited Findings
- Rule-ordered prompting [full]: frozen gpt-4o-2024-08-06, zero-shot, six classes (Center, Donut, Edge, Local, Random, Scratch), 9,000 WM-811K maps and 6,866 single-pattern MixedWM38 maps. Rendering: black background, gray wafer, white failed dies; 8-connected components; the K largest coloured (largest red), K=1 "single-region", K=5 "multi-region", with a legend. WM-811K overall accuracy: raw 43.7 %, single-region 80.1 %, multi-region 81.3 % (macro 79.1 %). MixedWM38 single-pattern: raw 37.5 %, single 93.3 %, multi 93.8 %; class names only without rules 63.6 %. — [arXiv 2610.35080](https://arxiv.org/html/2610.35080)
- Same paper: rule ORDER matters; the chosen order (Donut, Scratch, Edge, Random, Center, Local) gives 93.8 % and eight other orders 90.1-91.9 %. Per-class on WM-811K multi-region: Center 91.3, Donut 73.1, Edge 81.0, Local 76.4, Random 74.8, Scratch 80.9. Limitations stated: one model, one query per map, mixed types not evaluated, Near-full/None/Edge-Loc vs Edge-Ring distinction not covered. — [arXiv 2610.35080](https://arxiv.org/html/2610.35080)
- Text vs image [full appendix tail]: in a 50-wafer WM-811K pilot, the best accuracy with a text rendering of the map was 0.36, versus 0.72 for the same maps as images to one model and about 0.70 for a numeric classifier; the authors call it an interface limitation and warn it is exploratory. — [arXiv 2610.05031](https://arxiv.org/html/2610.05031v1)
- What signal the dataset carries [abstract]: with lot-grouped, deduplicated splits on 25,513 defect maps (8 classes), a CNN gets macro-F1 0.856 on original maps, 0.744 when failures are shuffled within 8 radial bins, 0.580 with only the failure count preserved, 0.383 from wafer layout alone. — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292)
- Classic hand-made features [snippet]: a 59-value feature set of density by region, Radon projections (0-180 degrees) and geometry of the largest defect region is standard on WM-811K (originating with Wu et al.'s SVM, average 83.1 %); a 2024 paper pairs them with autoencoder denoising and reports 98.56 % for its CNN on the full training set. — [arXiv 2411.11029](https://arxiv.org/pdf/2411.11029)
- DBSCAN is used to remove isolated failing dies and keep arbitrary-shape clusters before classification [snippet]. — [Hou et al., JETTA](https://www.eng.auburn.edu/~agrawvd/JETTA/FULL_ISSUE_40-4/P01_40-4_Hou_p419-433.pdf)

### Inferences
- A radial profile plus failure count alone carries most of the signal (0.744 of 0.856 macro-F1). A tiny classifier on about 10-20 numbers (failure fraction, 8 radial-bin densities, angular spread, largest-component size/elongation/edge contact) is a cheap, strong prior to multiply with the VLM, likely more useful than passing these numbers as prompt text.
- The text-only pilot argues against replacing the image with text; it does not test image PLUS a few computed facts (e.g. "largest cluster touches the edge over 70 degrees"), which remains untested and is cheap to try.
- Colouring the top-K connected components is a direct, training-free extension of our denoise-and-smooth rendering and is the single most evidence-backed rendering change found. Results come from GPT-4o, so the gain on a 4B model is unverified.
- The rule order result suggests a decision-list prompt (check the most distinctive pattern first, `Loc` last as the fallback) rather than an unordered list of definitions.

### Gaps
- No evidence found for polar-transform inputs to a VLM or foundation encoder, nor for median filter vs. DBSCAN vs. connected-component denoising compared head-to-head.
- No study found that gives computed geometric features as text alongside the image to an LLM on wafer maps.

## 4. Multi-label / mixed-type patterns (MixedWM38)

### Takeaway
Fully supervised models on MixedWM38 are saturated at about 98-99 %, but nothing found reports few-label or VLM multi-label results, so our 0.45 vs 0.63 micro-F1 has no published comparator. The most relevant ideas are separating patterns before classifying and calibrating per-class yes/no probabilities instead of trusting raw answers.

### Cited Findings
- Supervised ceiling [snippets]: 98.75 % (AlexNet-based), 98.6 % (DAP-Net, coordinate attention), 98.69 % with a 1.01 M-parameter network; a later preprint reports mAP 0.997 and tracks accuracy falling as the number of defects per wafer rises from 1 to 4. All use the full training set with differing protocols. — [RePEc listing](https://ideas.repec.org/a/bjf/journl/v10y2025i6p735-748.html); [IEEE Access 2025 (DOAJ)](https://doaj.org/article/aa1323655f18417d9354a082edd39caf); [arXiv 2605.16404](https://arxiv.org/pdf/2605.16404)
- Dataset facts [snippet]: 38,015 maps, 1 normal + 8 single + 29 mixed patterns, 8-bit multi-hot labels; the maintainers note corrected labels for classes C7 and C9. — [MixedWM38 repo](https://github.com/Junliangwangdhu/WaferMap)
- Pattern separation with weak labels [abstract]: SePArate segments each pattern inside a mixed wafer at pixel level using only image-level labels, via encoder pretraining, knowledge transfer for spatial cues, and training on SYNTHETIC mixed-defect data; says it outperforms baselines, no numbers in the abstract; search summary says it is evaluated on MixedWM38 and a private DRAM dataset [snippet]. — [arXiv 2608.30410](https://arxiv.org/abs/2608.30410)
- Self-supervised contrastive learning with global and local representations, then a limited number of labels, for mixed-type classification and segmentation [snippet]. — [Sensors 2025, PMC11860719](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11860719/)
- The zero-shot GPT-4o paper returns exactly one label and lists mixed types as future work [full]. — [arXiv 2610.35080](https://arxiv.org/html/2610.35080)
- Yes/no bias fixes [snippets]: ask each binary question twice with options swapped and average the "yes" probability; read probabilities from answer-token logits and apply per-class calibration or a small head; an inference-time logit-debiasing vector for option tokens; evaluate calibration per label with separate bins for predicted-positive and predicted-negative. — [preprints.org 202610.0848](https://www.preprints.org/manuscript/202610.0848); [arXiv 2509.16805](https://arxiv.org/pdf/2509.16805v1); [arXiv 2609.26468](https://arxiv.org/pdf/2609.26468)
- A paper titled "Large Language Models Do Multi-Label Classification Differently" exists and is on-topic for list generation behaviour; I did not open it [snippet, title only]. — [arXiv 2505.17510](https://arxiv.org/pdf/2505.17510)

### Inferences
- Because mixed wafers in MixedWM38 are built by superimposing single patterns, synthetic mixing of our few labeled single-pattern wafers (OR of two to four maps) is a free way to create multi-label training data for a probe; SePArate uses the same trick.
- Decompose-then-classify fits our pipeline: connected components separate spatially disjoint patterns (Center + Edge-Ring + Scratch), each component rendered alone and classified single-label, union of results. It cannot split overlapping patterns (Random or Near-full over anything), which need a wafer-level density test instead.
- For the per-class yes/no route, the 40 labeled wafers should be used to fit one threshold (or Platt scale) per class on the yes-probability; this is the same label budget the DINOv2 baseline uses and directly targets yes-bias.

### Gaps
- No published few-shot (tens of labels) or VLM multi-label number on MixedWM38 was found.
- No head-to-head study of per-class yes/no vs. list generation vs. set prediction for VLMs was found.

## 5. Few-shot ceiling on WM-811K with foundation-model features (DINOv2/DINOv3, SigLIP 2)

### Takeaway
No source gives a clean 1/5/10-shot table for DINOv2/DINOv3/SigLIP 2 on WM-811K. Available anchors: about 84 % for a frozen DINOv3 linear probe at roughly 100 labels per class, about 87 % with LoRA (validation), and 95.3 % claimed for DINOv2 + LoRA + metric learning with an unstated label count.

### Cited Findings
- DINOv3 linear probe 83.75 % and DINOv3 LoRA 86.9 % on 160 validation maps, 76-80 % on an unseen-lot holdout; 790 training maps across 8 classes, lot-grouped. — [waferVLM](https://github.com/jasonjiang8866/waferVLM)
- DINOv2 + "Patch+[CLS]" aggregation + few-shot metric learning + LoRA (0.67 % of parameters) reports a peak 95.32 % on WM-811K, IEEE Access 2026 [abstract]; shots per class and split protocol are not in the abstract. — [Zenodo record](https://zenodo.org/records/22207996)
- A prototypical-network few-shot paper on WM-811K exists (ICCAD 2021); the PDF could not be parsed, so no numbers are reported here [not read]. — [ICCAD 2021 PDF](https://www.cse.cuhk.edu.hk/~byu/papers/C126-ICCAD2021-Wafer.pdf)
- A self-published model card claims 99.5 % at 1 shot with DINOv2 ViT-L + prototypes on 9 wafer categories, but on grayscale microscopy images for a competition, not confirmed to be WM-811K [snippet; unverified]. — [HF model card](https://huggingface.co/Makatia/semiconductor-defect-classifier/blob/main/README.md)
- On SEM defect images (not wafer maps), DINOv2 transfer plus semi-supervised learning passed 90 % with fewer than 15 images per class [snippet]. — [arXiv 2506.03345](https://arxiv.org/pdf/2506.03345v1.pdf)
- Lot leakage: random splits let models exploit lot-specific patterns and inflate test scores; splits should be grouped by lot and deduplicated [abstract]. — [arXiv 2611.31292](https://arxiv.org/abs/2611.31292)

### Inferences
- Our DINOv2 probe at 84 % (300/class) sits right at the independently measured frozen-probe level (83.75 %), so the realistic ceiling for frozen features is mid-80s and high-80s to mid-90s needs encoder adaptation (LoRA) and/or more labels. A VLM at 61-66 % with 5 shots is therefore about 20 points under the frozen-feature ceiling, and most of that gap is closable only with training of some kind.
- If our splits are not lot-grouped, our numbers may be optimistic relative to waferVLM's holdout figures; worth checking before comparing.

### Gaps
- 1-, 5- and 10-shot accuracy for DINOv2/DINOv3/SigLIP 2 on WM-811K: not found in any source read. We may need to produce this table ourselves (it is cheap: features are already cached).

## 6. Validating on private company data without moving it; newer public datasets

### Takeaway
I found no authoritative, non-vendor source describing a standard procedure for on-prem PoC validation in fabs; what exists is vendor material agreeing that models run on-premises or air-gapped. Among newer public datasets, only SemiFA-930 pairs defect images with text, and it is small and mostly wafer-map/synthetic; a Kaggle long-tailed SEM set with 11 named classes is the most promising new SEM candidate but could not be inspected.

### Cited Findings
- Vendor reference designs and case studies describe self-hosted open-weight models inside the fab and an air-gapped Windows client + Linux GPU host; these give no validation protocol or accuracy audit [snippets, vendor sources]. — [codeatoms.ai](https://codeatoms.ai/wafer-defect-inspection-us/); [Aarya Global case study](https://www.aaryaglobalconsulting.com/en/case-studies/on-premise-ai-wafer-inspection)
- An MIT thesis on in-line macro-inspection validated a fab-floor proof of concept with AUC above 0.90 on out-of-distribution test sets, i.e. data from outside the training distribution was the acceptance test [snippet]. — [MIT DSpace](https://dspace.mit.edu/entities/publication/8832cdff-a7ac-465e-814c-ebee3f077482)
- waferVLM's stated evaluation practice [README]: whole-lot splits, quarantine of contradictory labels, an unseen-lot holdout, paired comparison of adapted vs. original model on the same maps, multiple seeds with confidence intervals; it also flags that loading pickle data executes code and that it does not measure normal-wafer false alarms or unknown defect types. — [waferVLM](https://github.com/jasonjiang8866/waferVLM)
- SemiFA-930 [abstract]: 930 images, nine classes, each paired with a failure-analysis narrative; images from procedural synthesis, WM-811K and MixedWM38; on Hugging Face; no dataset license stated on the paper page. — [arXiv 2604.13236](https://arxiv.org/abs/2604.13236)
- Long-Tailed SEM Wafer Defect Dataset on Kaggle [snippet; page did not render]: in-house SEM images from Zhejiang University, 11 categories including particle, hole, scratch, bridge; strongly long-tailed; tied to a 2026 paper. — [Kaggle](https://www.kaggle.com/datasets/cagrant/long-tailed-sem-wafer-defect-dataset)
- MIIC SEM anomaly dataset (about 25,000 images) was re-benchmarked in 2025 for anomaly detection; it has no class names or text [snippet]. — [arXiv 2505.07576](https://arxiv.org/html/2505.07576v1)
- Carinthia-S class count is reported inconsistently by mirrors (five anonymized classes vs. six) [snippet]. — [Ultralytics mirror](https://platform.ultralytics.com/ultralytics/datasets/carinthia-s-wafer-defects)

### Inferences
- A practical package, assembled from the practices above rather than from a single standard: (1) one container or one script + pinned requirements, with model weights downloaded once and copied in (offline mode, no network calls, no telemetry); (2) input = a folder of images plus an optional CSV of labels, output = predictions CSV + a metrics report that contains only aggregate numbers and can leave the site after review; (3) the company's engineer runs it; raw images, per-image outputs and any fitted heads stay inside; (4) class definitions and the 5 examples per class supplied by the company in their own taxonomy, since our approach is definition-driven.
- Metrics to report: macro-F1 and per-class recall/precision with confusion matrix (accuracy is misleading because about 85 % of WM-811K-like data is `none`), false-alarm rate on normal wafers, abstention/unknown rate, and the same numbers for the DINOv2-only baseline on identical data, split by lot and by time.
- Label count for a pilot (my arithmetic, normal-approximation 95 % interval): at a true per-class recall of 0.85, 30 test wafers per class gives about +/-13 points, 50 gives +/-10, 100 gives +/-7; 500 test wafers overall gives about +/-3 on overall accuracy. So roughly 50-100 labeled test wafers per class (plus the 5-16 examples per class used as shots) is the minimum for per-class claims; rare classes will have wide intervals and should be reported as such.
- Before going on-site, rehearse the whole procedure on a public dataset the pipeline has never been tuned on (e.g. the Kaggle long-tailed SEM set or MixedWM38 single-pattern subset with a different class naming) to simulate "new taxonomy, no tuning allowed".

### Gaps
- No authoritative (SEMI standard, IDM/foundry publication, or peer-reviewed) description of fab data-handling expectations or PoC acceptance criteria was found; the above is assembled practice, not a cited standard. The company's own IT/security and quality teams must define this.
- No published guidance on pilot sample sizes specific to defect classification was found.
- No new 2025-2026 public dataset with WRITTEN class definitions for SEM or optical defects was confirmed; the Kaggle long-tailed SEM set's size, license and definitions could not be read.
