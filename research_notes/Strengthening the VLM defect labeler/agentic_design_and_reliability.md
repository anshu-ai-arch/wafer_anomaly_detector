# Agentic design and reliability techniques for a VLM defect labeler

Evidence-status tags used on every finding:
- **[read]** = I fetched the paper's HTML full text this session and the numbers come from that read (via a summarising fetch tool, so table-level numbers should be spot-checked before being quoted in a paper).
- **[abstract]** = only the abstract page was read this session.
- **[snippet]** = only a search-result snippet was seen; not verified against the paper.
- **[recalled]** = well-known paper cited from my prior knowledge; NOT re-read this session. Numbers given are the ones I am confident appear in the abstract, but verify before quoting.

Arithmetic I did myself is placed under "Inferences", not "Cited Findings".

---

## 1. Agentic visual reasoning with tools (general and industrial/semiconductor); what tools, what gains, can <= 9B open models do tool calling?

### Takeaway
The industrial-inspection agents of 2025-2026 converge on a very small tool set: **zoom/crop on a suspicious region, retrieve a normal/reference image for comparison, retrieve similar past cases/memory, and (sometimes) image enhancement or text knowledge lookup**; these give large reported gains, but for small open models (3B-8B) the gains appear only after tool-aware fine-tuning (SFT + RL), and untrained tool exposure can lower accuracy by 6-13 points. For a training-free 4B model, the defensible "agent" is one where the model (or its calibrated uncertainty) *selects* among a few code-executed tools, not free-form tool calling.

### Cited Findings

**General tool-using visual reasoning**
- ViperGPT has an LLM write Python that calls a fixed vision API (detection, VQA, crop, etc.); VisProg does the same with a module library; both rely on a strong code LLM as planner, not a small VLM. [recalled; snippet confirms the description of ViperGPT] — [ViperGPT](https://arxiv.org/abs/2303.08128); [VisProg](https://arxiv.org/abs/2211.11559)
- Visual Sketchpad gives the model drawing tools plus specialist vision models (segmentation masks, crop, bounding boxes, zoom, overlay). Reported average gains of 12.7% on math tasks and 8.6% on vision tasks over the no-sketch baseline, with GPT-4o as the base model (V*Bench 80.3%). All results are with frontier proprietary models. [recalled numbers; snippet confirms tool list] — [Visual Sketchpad, NeurIPS 2024](https://arxiv.org/abs/2406.09403)
- Set-of-Mark overlays numbered marks from a segmenter (SAM etc.) on the image so the VLM can refer to regions; demonstrated on GPT-4V. [recalled] — [Set-of-Mark](https://arxiv.org/abs/2310.11441)
- "MLLMs Know Where to Look" (ICLR 2025): training-free cropping (ViCrop) driven by the MLLM's own attention/gradient maps; the models attend to the right region even when they answer wrongly; all ViCrop variants improved 7B models (InstructBLIP, LLaVA-1.5) on detail-sensitive benchmarks while keeping performance on large-object benchmarks. Exact deltas not retrieved. [snippet] — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)

**Small open models and tool calling**
- A Qwen2.5-VL-3B model trained with RL to call a zoom tool improved detail VQA; the authors found a simple YAML-like tool-call format was easier for the small model than JSON, and that without it the model zoomed into tiny, meaningless regions. [snippet] — [Reinforcing VLMs to Use Tools..., arXiv 2506.14821](https://arxiv.org/html/2506.14821v3)
- "What Does Vision Tool-Use RL Really Learn?" (Qwen2.5-VL-7B and Qwen3-VL-8B, GRPO on ~15k samples, six benchmarks incl. V*, HR-Bench 4K/8K): tool contribution to total learning progress was only 0.30 (Qwen2.5-VL) and 0.22 (Qwen3-VL), i.e. >70% of the gain was intrinsic, tool-free improvement. **Showing the tool schema but forbidding execution lowered accuracy by 5.8 points (48.4 -> 42.6) on Qwen2.5-VL and 13.0 points (53.0 -> 40.0) on Qwen3-VL.** Of 100 sampled no-call failures, 82 were cases where the model should have called the tool. Authors' conclusion: current RL teaches models to "coexist safely with tools rather than master them". [read] — [arXiv 2602.01334](https://arxiv.org/html/2602.01334v2)

**Industrial anomaly / defect agents**
- AgentIAD (Dec 2025; v2 2026): single agent on **Qwen2.5-VL-3B**, vision encoder frozen. Tools: Perceptive Zoomer (crop of suspicious region), Comparative Retriever (fetches a normal reference image), Web Searcher (text knowledge). Training: tool-aware SFT on GPT-4o-assisted trajectories, then GRPO RL with perception + "tool discipline" rewards. MMAD average 82.88 vs 62.94 for the untuned 3B base, 76.96 for AnomalyR1 (3B) and 74.92 for GPT-4o. Binary anomaly accuracy ablation: base+CoT 47.62; +zoom 92.20; +retriever 95.52; both 95.81; +RL 97.46. Web search was invoked in 18.2% of cases (+0.45 s). **GPT-4o given the same zoom/retriever tools but no tool-aware training averaged only 70.31** on that binary benchmark, which the authors use to argue tool-aware training is necessary. Caveats noted in the paper: evaluation protocols are not strictly equal to 1-shot baselines. [read] — [AgentIAD](https://arxiv.org/html/2512.13671v2)
- AnomalyAgent (May 2026): **training-free** planner/reasoner/reflector loop; tools are image enhancement (denoise, deblur, CLAHE brightness, Real-ESRGAN super-resolution), CLIP retrieval, template comparison, and a normal-reference memory bank (CLIP embeddings + captions + reasoning traces). Uses GPT-5.1 / GPT-4.1-mini, not small open models. Zero-shot average 73.0 AUROC / 77.9 F1-max vs WinCLIP 70.3 / 66.0; 4-shot 75.5 / 79.6 vs WinCLIP+ 72.7 / 72.9. Ablation on MVTec (GPT-4.1-mini): 65.8 -> 81.4 AUROC with the full agent; few-shot memory + calibration 83.5. On MVTec-LOCO adding reflection and visual tools slightly *dropped* AUROC. Trained methods (AnomalyCLIP, InCTRL) still score higher on some datasets. No cost/number-of-calls reported; no small open MLLM tested. [read] — [AnomalyAgent](https://arxiv.org/html/2605.30140)
- IndusAgent (May 2026): tool-augmented agent for open-vocabulary IAD with dynamic region cropping, high-frequency feature enhancement and prior retrieval, trained with agentic RL. [snippet only] — [IndusAgent](https://arxiv.org/html/2605.20682)
- MMAD benchmark (ICLR 2025) is the standard MCQ benchmark for MLLMs on industrial anomaly questions; GPT-4o ~74.9% average. [recalled; figure matches the AgentIAD table read this session] — [MMAD](https://arxiv.org/abs/2410.09453)
- AnomalyGPT (AAAI 2024) is the pre-agent baseline: fine-tuned LVLM with an image decoder and prompt learner, no tools; reported 86.1% accuracy, 94.1% image AUC on MVTec-AD with one normal shot. [recalled] — [AnomalyGPT](https://arxiv.org/abs/2308.15366)
- O-VAD (industrial video): agentic framework; authors note performance drops for anomalies that depend on invisible physical properties or precise specifications. [snippet] — [O-VAD](https://arxiv.org/pdf/2607.18142)

**Semiconductor-specific**
- SemiFA (Apr 2026): four-agent LangGraph pipeline for failure-analysis report generation; defect describer uses **DINOv2 embeddings + LLaVA-1.6**; classifier head 92.1% accuracy (macro-F1 0.917) on only 140 validation images; authors say scaling to real fab data is future work. [snippet] — [SemiFA](https://arxiv.org/html/2604.13236v1)
- FabGPT (2024): multimodal model for SEM defect detection, root-cause analysis and fab Q&A on an in-house dataset; not agentic. [snippet] — [FabGPT](https://arxiv.org/html/2407.10810v2)

### Inferences
- The user's observation that "adding a zoomed view lowered accuracy" is consistent with published evidence: for 7-8B Qwen-VL models, merely introducing tool schema costs 6-13 points until RL removes the harm (2602.01334), and untuned GPT-4o with zoom+retriever tools underperformed (AgentIAD). Zoom is not free for untrained models.
- The tools with the best evidence in inspection are **reference/normal-image comparison** (largest single ablation gain in AgentIAD: 95.52 alone) and **case memory retrieval** (AnomalyAgent few-shot gains). The current system already has the ingredients (DINOv2 retrieval, example images); the agentic step is letting the decision state choose *which* references to pull (e.g. "show me the nearest confirmed case of class B and the nearest of class C") rather than a fixed set.
- I found no inspection-agent paper giving the VLM classical **measurement tools** (size/aspect ratio/position from a SAM mask) with an ablation; Visual Sketchpad is the nearest evidence that giving geometric/specialist-tool output helps, and only for frontier models. Measurement via SAM/SAM2 + code, fed to the VLM as text facts or checked in code against the written class definition, is plausible but unproven for small models.
- Practical definition of "agent" a reviewer will accept, supported by these papers: (1) a state (belief over classes + which evidence has been gathered), (2) a choice among actions whose selection depends on that state (retrieve contrastive references, compare with golden/normal image, measure, escalate, abstain), (3) a stopping rule. AgentIAD formalises exactly this as an MDP. A training-free version can implement action selection with constrained decoding over a 3-5 item action menu (letter logits again) or a code policy driven by calibrated uncertainty, avoiding free-form JSON tool calls that small models format unreliably (2506.14821).
- If fine-tuning is allowed later, AgentIAD shows a 3B Qwen-VL can be made a strong tool user with SFT on teacher trajectories + GRPO; this fits a 16 GB T4 for inference but the training cost is not reported in what I read.

### Gaps
- No peer-reviewed agentic system for semiconductor *defect image classification* with tool ablations was found; SemiFA is the closest and is small-scale (140 validation images).
- No evidence found for Qwen3.5-4B specifically, nor for training-free tool calling on <= 9B models in inspection.
- No vendor white paper (KLA, Applied, Onto, Landing AI etc.) with quantitative agentic-AOI evidence was found in the searches run.
- IndusAgent and ViCrop numbers were not read; IndusAgent's base-model size is unknown to me.

---

## 2. Adaptive computation: escalate only uncertain images

### Takeaway
Confidence-gated cascades (cheap model answers; defer to a bigger model or human when confidence is low) are well supported for LLMs, and the literature agrees the gain depends almost entirely on how well the confidence score *ranks* errors (AUROC of confidence vs correctness), not on calibration. I found no VLM-inspection-specific cascade study.

### Cited Findings
- FrugalGPT: LLM cascade with a learned scorer deciding when to stop; reported matching the best single model at up to 98% lower cost. [recalled] — [FrugalGPT](https://arxiv.org/abs/2305.05176)
- "Cascaded Language Models for Cost-Effective Human-AI Decision-Making": three tiers — cheap model, larger model regenerates when confidence is low, human expert when uncertainty remains; thresholds updated online from human feedback. [snippet] — [arXiv 2506.11887](https://arxiv.org/html/2506.11887v3)
- "Cost-Saving LLM Cascades with Early Abstention": merges selective prediction with cascades; very hard low-confidence queries are abstained on early instead of being passed up. [snippet] — [arXiv 2502.09054](https://arxiv.org/html/2502.09054v2)
- "Is Escalation Worth It? On the Depth of LLM Cascades": derives optimal deferral boundaries and decomposes the accuracy gain of score-based over random escalation into AUROC terms. [snippet] — [arXiv 2605.06350](https://arxiv.org/pdf/2605.06350)
- Bi-directional cascading: using confidence from both small and large model (with a proxy for the large model's confidence) beats small-model-confidence-only deferral. [snippet] — [arXiv 2504.19391](https://arxiv.org/html/2504.19391v2)
- Agreement across an ensemble of small-model outputs works as a deferral signal in place of token-level confidence. [snippet] — [arXiv 2509.21837](https://arxiv.org/html/2509.21837v3)
- AgentIAD's "behaviour reward" penalises unnecessary tool calls; removing reward terms raised tool invocations (7039 vs 6774) without improving decisions, and removing the behaviour reward slightly lowered accuracy (96.77 vs 97.46) — evidence that *indiscriminate* extra steps do not help. [read] — [AgentIAD](https://arxiv.org/html/2512.13671v2)

### Inferences
- A defensible adaptive design: Stage 0 DINOv2 kNN; if the kNN margin is high and the VLM agrees with high permutation-averaged confidence, stop (1 VLM call). Otherwise escalate through a short ordered menu: (a) widen the shortlist / add "none of these", (b) fetch contrastive reference pairs for the two leading classes, (c) per-criterion yes/no check, (d) human. Each step must be validated by a risk-coverage curve on the held-out set: keep a step only if it lowers selective risk at the same coverage.
- Because escalation value is governed by error-ranking quality, the first metric to report is AUROC (confidence vs correct) and AURC for each candidate signal (letter prob, permutation-averaged prob, DINOv2 margin, DINOv2-VLM agreement), before building any cascade.
- On 2x T4, a "larger model" tier is constrained; the second tier can instead be a *different* model family of similar size (diversity) or the same model with more/contrastive examples. No evidence was found comparing these two options.

### Gaps
- No study found that measures cascade gains for VLM image classification or inspection specifically.
- No evidence on "more in-context examples only when unsure" as an escalation step.

---

## 3. Self-verification, self-consistency, debate: when they help and when they hurt

### Takeaway
For perception-bound classification, added textual reasoning tends to hurt (and hurts more the longer it is), which matches the "describe first" regression; the verification that is supported is *non-verbal* — repeating the same forced-choice under permuted options/examples/views and aggregating logits — or post-hoc verification done after the answer is locked.

### Cited Findings
- "Mind Your Step (by Step)" (ICML 2025): CoT reduced performance on tasks where verbal deliberation hurts humans; on a visual task with stimuli poorly captured by language (face recognition; 500 problems, 2500 faces) CoT reduced accuracy in **all six VLMs** tested; linked to verbal overshadowing. [snippet] — [arXiv 2410.21333](https://arxiv.org/html/2410.21333v4)
- "Can Textual Reasoning Improve the Performance of MLLMs on Fine-grained Visual Classification?" (Jan 2026): "longer textual reasoning consistently lowers classification accuracy" (the "Cost of Thinking"), across zero-shot and several training paradigms; fix proposed is RL fine-tuning that constrains reasoning length (ReFine-RFT). No numbers in the abstract. [abstract] — [arXiv 2601.06993](https://arxiv.org/abs/2601.06993v1)
- Self-consistency (sample several reasoning paths, majority vote) was established on arithmetic/commonsense *reasoning* tasks, not perception. [recalled] — [Wang et al. 2022](https://arxiv.org/abs/2203.11171)
- Chain-of-Verification: draft answer -> plan verification questions -> answer them independently -> revise; reduced hallucinations in list/long-form generation. Designed for generation, not forced-choice classification. [recalled] — [CoVe](https://arxiv.org/abs/2309.11495)
- "When Should a Language Model Trust Itself? Same-Model Self-Verification as a Conditional Confidence Signal" (2026) exists; from the title it treats same-model verification as only conditionally useful. Content not read. [snippet/title only] — [arXiv 2605.02915](https://arxiv.org/pdf/2605.02915)
- LLMs show overconfidence in their initial choice and under-confidence when criticised, which modulates change-of-mind — a known hazard for debate/critique loops. [snippet/title only] — [arXiv 2507.03120](https://arxiv.org/pdf/2507.03120)
- AnomalyAgent: reflection + tools helped MVTec (65.8 -> 73.4 AUROC) but slightly lowered MVTec-LOCO — verification loops are dataset-dependent even with frontier models. [read] — [AnomalyAgent](https://arxiv.org/html/2605.30140)
- Medical VLM study (Qwen3-VL, InternVL3, LLaVA-NeXT, 2B-38B): overconfidence is not fixed by scaling or by prompting (CoT, verbalised confidence); post-hoc Platt scaling consistently beat prompt strategies. [snippet] — [arXiv 2604.02543](https://arxiv.org/html/2604.02543v1)

### Inferences
- Rule of thumb from the evidence: verification helps when the error is in *reasoning or bias* (letter/position bias, example-order effects) and hurts when the bottleneck is *perception*, because the model then reasons over its own lossy description. Defect-type discrimination is perception-bound, so keep the decision a direct forced choice and generate the explanation after the answer (as the system does).
- Cheap self-consistency that fits the constraint: 2-4 forward passes with cyclic option permutations and/or different retrieved example sets, average the debiased letter probabilities. This doubles as a confidence estimate (Section 4) and needs no generation tokens.
- A verifier is best framed as independent closed questions ("Is there a closed ring-shaped contour? yes/no" by logit) on criteria that *discriminate* the top-2 classes, asked without revealing the predicted class, then compared in code against the class definition. This avoids the change-of-mind/sycophancy dynamics of open critique.
- Multi-agent debate: no evidence found that it helps small-VLM image classification; given the cost and the findings above, it is hard to justify here.

### Gaps
- Did not read numbers for 2601.06993, 2410.21333 (only snippet/abstract); the size of the CoT penalty for FGVC is unverified.
- No paper found measuring multi-view (crop/zoom) *voting* versus multi-view *in-context* for small VLMs; the user's own negative zoom result is the only data point on the latter.

---

## 4. Confidence: calibrating MCQ logits, conformal prediction with small calibration sets, selective prediction, and combining with a shortlist

### Takeaway
Use (i) option-ID debiasing (PriDe or permutation averaging), then (ii) one-parameter post-hoc scaling (temperature/Platt) fitted on a held-out labelled set, then (iii) split conformal prediction to turn scores into prediction sets with a stated coverage; report risk-coverage/AURC. Post-hoc calibration fixes the numbers but not the ranking of errors, and the shortlist makes probabilities conditional — the shortlist's miss rate must be accounted for explicitly.

### Cited Findings
- PriDe (ICLR 2024): LLMs have "selection bias" toward particular option IDs, mostly token-level prior on the ID; PriDe estimates that prior by permuting options on a small fraction of test items (e.g. 5%; stable between 2% and 20%) and divides it out for the rest; label-free, inference-time, cheaper than cyclic or full permutation and reported as better debiasing. [snippet] — [Zheng et al., arXiv 2309.03882](https://arxiv.org/abs/2309.03882)
- Contextual calibration: estimate the prompt's bias with a content-free input (e.g. "N/A") and apply an affine correction; reported up to ~30 points absolute accuracy improvement and lower variance across prompts for GPT-3-era models. [recalled] — [Zhao et al. 2021](https://arxiv.org/abs/2102.09690)
- Batch Calibration (ICLR 2024): zero-shot, inference-only; estimates the contextual bias as the mean score over a batch of unlabeled inputs and subtracts it; a few-shot variant (BCL) learns one strength parameter from labels; evaluated on PaLM 2 **and CLIP** across 10+ text and image classification tasks, best average among contextual/domain-context/prototypical calibration baselines. [snippet] — [Zhou et al., arXiv 2309.17249](https://arxiv.org/abs/2309.17249)
- Temperature scaling (one scalar fitted by NLL on held-out data) preserves the arg-max, hence accuracy. [recalled, and restated in a 2026 snippet that fits temperature on a 20% held-out subset per model-dataset pair] — [Guo et al. 2017](https://arxiv.org/abs/1706.04599); [arXiv 2604.17274](https://arxiv.org/html/2604.17274v1)
- An empirical study found VLMs (CLIP-style) are well calibrated after temperature scaling on both in- and out-of-distribution test sets. [snippet] — [arXiv 2402.07417](https://arxiv.org/pdf/2402.07417)
- Post-hoc calibration (Platt) reduces calibration error for generative medical VLMs but leaves AUROC (error discrimination) unchanged. [snippet] — [arXiv 2604.02543](https://arxiv.org/html/2604.02543v1)
- Conformal prediction for LLM multiple choice (Kumar et al. 2023): softmax over option-letter logits as the score (LAC); alpha = 0.1; 50/50 calibration/evaluation splits per subject averaged over 100 trials; coverage guarantee held across subjects on average, with trial-to-trial variance that shrinks with calibration size. [snippet] — [arXiv 2305.18404](https://arxiv.org/abs/2305.18404)
- Angelopoulos & Bates tutorial: split conformal gives marginal coverage >= 1 - alpha for any model under exchangeability; conditional on the calibration set, coverage is Beta-distributed, Beta(n+1-l, l) with l = floor((n+1) alpha); they suggest n about 1000 is sufficient for most purposes. [recalled; not retrieved this session] — [arXiv 2107.07511](https://arxiv.org/abs/2107.07511)
- "Conformal Prediction for Zero-Shot Models" (CVPR 2025): split conformal on CLIP-style models with a small labelled calibration set; warns the guarantee fails if test scores are not exchangeable with calibration; proposes transductive Conf-OT. [snippet] — [arXiv 2505.24693](https://arxiv.org/html/2505.24693v1)
- "Are foundation models for computer vision good conformal predictors?": vision and VLM foundation models conformalise better than supervised counterparts; APS keeps marginal coverage in harder scenarios; few-shot adaptation improves set efficiency; confidence calibration tends to shrink the coverage gap but can reduce set efficiency. [snippet] — [arXiv 2412.06082](https://arxiv.org/html/2412.06082v3)
- Clinical MCQ benchmark: 85-94% empirical coverage against a 90% target with average set sizes about 1.1-1.4 options. [snippet] — [arXiv 2506.10769](https://arxiv.org/pdf/2506.10769)
- Selective classification / risk-coverage: Geifman & El-Yaniv define selective risk at a coverage level and a guaranteed-risk threshold selection; AURC (area under risk-coverage curve) is the standard summary. [recalled] — [Selective Classification for DNNs](https://arxiv.org/abs/1705.08500); [AURC paper](https://arxiv.org/abs/1805.08206)
- Another VLM confidence signal reported in 2026: the gap between hidden states for the real image versus a blank image predicts correctness (a grounding signal). [snippet] — [arXiv 2604.17274](https://arxiv.org/html/2604.17274v1)

### Inferences
- **Why the shortlist makes confidence over-confident (my reasoning, no direct source found):** the letter softmax is P(class | image, class in shortlist), renormalised over 2-3 options. True confidence is P(c|x) = P(c in S | x) x P(c | x, c in S). The first factor (shortlist recall, possibly conditional on the DINOv2 margin) is silently set to 1. Fixes: (a) estimate shortlist recall on held-out data, ideally binned by DINOv2 top-k similarity margin, and multiply; (b) add an explicit "none of the above / other" option whose logit carries the residual mass; (c) skip the factorisation and fit one small calibrator (logistic regression) on held-out features [max letter prob, margin between top-2 letters, DINOv2 top-1 similarity, DINOv2 margin, DINOv2-VLM agreement] -> P(correct); (d) conformalise at the pipeline level (score = final calibrated probability of the true class, with a class not in the shortlist getting score 0), which makes the coverage guarantee include shortlist misses automatically.
- **Calibration-set size arithmetic (computed by me from the Beta formula above, alpha = 0.1):** std of realised coverage is about sqrt(alpha(1-alpha)/(n+1)): n=100 -> ~0.030 (roughly 0.84-0.96 at 2 sigma); n=300 -> ~0.017; n=500 -> ~0.013; n=1000 -> ~0.0095 (roughly 0.88-0.92). Minimum n for a non-trivial quantile is n >= 1/alpha - 1 (9 for 90%, 19 for 95%, 99 for 99%). Class-conditional coverage needs this *per class*, so rare defect classes with < 20-30 calibration images cannot support a meaningful 95% per-class guarantee; pool rare classes or report marginal coverage only.
- With 2-3 options, conformal sets are tiny by construction; the useful operational reading is: set size 1 -> auto-label, set size >= 2 or empty/"other" -> human review. This gives the review flag a statistical meaning ("the true class is in the set >= 90% of the time") instead of an arbitrary threshold.
- Recommended order of operations: permutation/PriDe debias -> temperature (or Platt) on debiased log-probs -> calibrator including DINOv2 features -> conformal threshold. Report ECE (with few bins given small n), Brier, AUROC of confidence vs correctness, AURC, and the risk at fixed coverage (e.g. error rate on the 80% most confident). Calibration and conformal sets must be disjoint from images used as in-context examples or DINOv2 gallery.
- Exchangeability is the weak point in a fab (new lots, tools, process drift): re-check coverage on a rolling window of human-reviewed images and recalibrate; the CVPR 2025 zero-shot paper flags the same risk.
- Since post-hoc scaling does not improve error ranking (2604.02543), better AUROC has to come from new signals: permutation disagreement, DINOv2-VLM disagreement, real-vs-blank-image gap.

### Gaps
- No paper found that studies calibration of a *retrieval-shortlist + VLM MCQ* two-stage classifier or publishes the factorisation above; it is my derivation and should be validated empirically.
- No study found that directly evaluates option-permutation averaging as a calibration method for VLM (image) multiple choice; PriDe's evidence is on text LLMs.
- Angelopoulos & Bates details are from memory; PriDe, Batch Calibration and Kumar et al. numbers were seen as snippets only.

---

## 5. Explanation faithfulness: tests, hallucination probes, and human audit protocols

### Takeaway
Published tests show open VLM explanations are often unfaithful (counterfactual consistency about 0.44-0.56 for 7-14B open models), so explanations should be presented as *audited rationales* backed by (a) counterfactual/consistency checks and (b) a small blinded human audit; the nearest published audit for anomaly explanations used 2 experts, a 1-5 faithfulness score plus incorrect-claim flags, on 40 images.

### Cited Findings
- EDCT (NeurIPS 2025): (1) get answer + explanation; (2) an LLM extracts the visual concepts the explanation cites; (3) an image editor minimally alters each concept (one counterfactual per sample); (4) re-query and have an LLM judge score Prediction Change (answer consistent with the edit, 0/1) and NLE Concept Consistency (new explanation reflects the change, 0/1); CCS = PCS x NCC averaged. On 120 curated OK-VQA items: Llama-3.2-Vision-11B 0.435 +/- 0.116, Pixtral-12B 0.504, InternVL3-14B 0.556, **Qwen2.5-VL-7B 0.559 +/- 0.036**, Gemini 2.5 Flash 0.674. The extractor/judge LLM mattered more than the image editor. No human validation of the judge is reported. [read] — [EDCT, arXiv 2510.00047](https://arxiv.org/html/2510.00047v1)
- A 2026 follow-up adapts counterfactual tests to VLM chain-of-thought using object-removal edits and checks whether explanations mention the edited evidence; framed as behavioural tests, not access to internal computation. [snippet] — [arXiv 2609.06704](https://arxiv.org/pdf/2609.06704)
- "Do Vision & Language Decoders use Images and Text equally?": VLMs are less self-consistent than LLMs, and text contributions generally outweigh image contributions, more so when generating explanations. [snippet] — [arXiv 2404.18624](https://arxiv.org/html/2404.18624v2)
- Turpin et al.: biasing features in the prompt (e.g. reordering options so the answer is always "A") change LLM answers while CoT explanations almost never mention the bias; accuracy dropped by up to 36% in their setup. [recalled] — [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388)
- POPE: polling-style yes/no probes ("Is there a <object> in the image?") with random, popular and adversarial negatives to measure object hallucination; models show a bias to answer "yes". [recalled] — [POPE, arXiv 2305.10355](https://arxiv.org/abs/2305.10355)
- "Believing without Seeing": scores an explanation by decomposing it into atomic facts about the image and verifying each (Visual Fidelity), plus Contrastiveness (does the explanation distinguish the answer from alternatives). [snippet] — [arXiv 2509.25844](https://arxiv.org/html/2509.25844v3)
- AnomalyJev (2026): claim-level verification of image-anomaly explanations; human study with **two experts**, faithfulness rated 1-5 plus flags for incorrect claims, completeness rated separately, raters blinded to the generating model, omissions not penalised under faithfulness; visual-anomaly subset of **40 images**; raw agreement 91.6% (faithfulness) and 89.1% (completeness), not chance-corrected. [snippet] — [AnomalyJev, arXiv 2610.27565](https://arxiv.org/pdf/2610.27565)
- ThinkAnomaly (industrial inspection): evaluates rationales by automatic rationale-evidence alignment plus human preference; reports that higher faithfulness correlates with better decisions. Rater counts not seen. [snippet] — [search result listing; paper URL not confirmed](https://aclanthology.org/2026.acl-long.673.pdf)
- In an image-generation human-eval study, VLM-human agreement lagged human-human agreement specifically on artifact/visual-defect criteria — an argument against relying solely on a VLM judge for defect explanations. [snippet] — [ImagenWorld, arXiv 2603.27862](https://arxiv.org/pdf/2603.27862)

### Inferences
- Cheap automated checks that fit the constraints (my proposals, assembled from the methods above):
  1. **Criterion-decision consistency (code only):** the explanation is already criterion-by-criterion; require a structured verdict per criterion and check in code that the verdict vector entails the chosen class under the written definition. Report the inconsistency rate.
  2. **Blind criterion probes (POPE-style):** ask each discriminating criterion as an isolated yes/no logit question without the predicted class in context; compare with the explanation's claim. Include negatives (criteria of the other shortlisted class) to detect yes-bias. Costs 2-4 short calls, run only on flagged or audited images.
  3. **Label-swap / biased-prompt test (Turpin-style):** rerun with permuted options or a misleading hint; if the answer flips but the explanation never cites the cue, explanations are rationalisations. Run offline on a sample.
  4. **Counterfactual image tests without a generative editor:** mask or inpaint the SAM-segmented defect region, or swap in the golden/normal reference patch; a faithful system should change its answer (to "no defect"/other) and its cited criteria. This is an EDCT analogue that avoids needing FLUX on a T4. Also the "blank-image" test: explanation content that survives image removal is prior-driven.
  5. **Grounding check:** ask the model to point (box) to the evidence for each satisfied criterion and compute overlap with the DINOv2/SAM defect region.
- Human audit design (inference from AnomalyJev plus standard binomial statistics): 2 process engineers, blinded to confidence and to each other; per explanation rate each claimed criterion as correct / incorrect / not visible, plus an overall 1-5 faithfulness and a completeness score; report claim-level error rate and Cohen's kappa. Sample size by my arithmetic: a binomial proportion near 0.8-0.9 has a 95% CI half-width of about +/-0.08 at n=100, +/-0.055 at n=200, +/-0.04 at n=400; so 100-200 explanations, stratified by class and by correct/incorrect prediction and confidence bin, is a defensible small audit. Published precedents are smaller (40 images; 120 items for EDCT).
- Reporting language: call the output a "post-hoc rationale with measured criterion-level accuracy of X%" rather than "the reason for the decision"; the literature above does not support the stronger claim for 4-9B open VLMs.

### Gaps
- No standard, published sample-size recommendation or rubric for auditing VLM rationales in industrial defect settings was found; AnomalyJev is the only close precedent and I saw only a snippet.
- No evidence found on explanation faithfulness of Qwen3.5-class 4B models; EDCT's smallest model was 7B.
- Whether masking/inpainting counterfactuals on SEM/optical defect images yield in-distribution images is untested in anything I found.

---

## 6. Combining a VLM with a vision-only model (DINOv2): ensembling and disagreement routing

### Takeaway
Direct evidence for DINOv2-vs-generative-VLM disagreement routing is thin; what exists supports heterogeneous ensembles (DINOv2 + VLM/CLIP) for fine-grained few-shot tasks and agreement-based deferral in cascades, so disagreement as a review/escalation trigger is a reasonable but locally-to-be-validated design.

### Cited Findings
- SemiFA pairs DINOv2 embeddings with LLaVA-1.6 in a semiconductor failure-analysis pipeline; a classifier head reaches 92.1% on 140 validation images. [snippet] — [SemiFA](https://arxiv.org/html/2604.13236v1)
- A FungiCLEF 2025 fine-grained few-shot system combined multimodal BioCLIP fine-tuning with a DINOv2 ensemble (Recall@5 0.574 on test). [snippet] — [CEUR-WS Vol-4038 paper 236](https://ceur-ws.org/Vol-4038/paper_236.pdf)
- Neither CLIP zero-shot nor DINOv2 kNN alone matches supervised models, motivating combination; DINOv2 adapts easily to few-shot via kNN/prototypes. [snippet] — [Revisiting Active Learning in the Era of Vision Foundation Models](https://arxiv.org/html/2401.14555v2)
- "MLLM-Routed Heterogeneous Ensembles for Robust Cross-Dataset Image Classification" (2026) exists and appears directly on topic, but only its title/authors could be read (PDF not parseable). [title only] — [arXiv 2608.13463](https://arxiv.org/abs/2608.13463)
- A 2026 paper studies predicting where models such as CLIP and DINOv2 disagree (high- vs low-agreement queries). [snippet] — [arXiv 2609.39848](https://arxiv.org/pdf/2609.39848)
- Agreement among outputs is an effective deferral signal in LLM cascades. [snippet] — [arXiv 2509.21837](https://arxiv.org/html/2509.21837v3)
- AgentIAD/AnomalyAgent both use an embedding retriever (CLIP or similar) to supply reference images/memory to the VLM, i.e. vision-only retrieval + VLM judgement is the dominant pattern in inspection agents. [read] — [AgentIAD](https://arxiv.org/html/2512.13671v2); [AnomalyAgent](https://arxiv.org/html/2605.30140)

### Inferences
- The current design uses DINOv2 only as a filter and then discards its score. Three low-cost upgrades: (1) keep the DINOv2 kNN class posterior and fuse it with the debiased VLM posterior (weighted log-linear pooling, weight fitted on held-out data); (2) use DINOv2-top-1 vs VLM disagreement as a binary feature in the confidence calibrator and as an escalation trigger; (3) when they disagree, the agent action is "retrieve nearest confirmed examples of both contested classes and re-ask" (the Comparative-Retriever pattern).
- Errors of a self-supervised kNN and a language-conditioned VLM are plausibly less correlated than two VLM runs, so agreement should be a stronger correctness signal than self-consistency of one model; this must be checked on the held-out set (accuracy when agree vs disagree, and the share of images in each bucket).
- Caveat: because the VLM only sees DINOv2's shortlist and DINOv2-retrieved examples, the two are not independent; "agreement" is partly induced. Measure agreement against a VLM run with a random or widened shortlist on a sample to quantify this.

### Gaps
- No controlled study found of disagreement-based routing between DINOv2 kNN and a generative VLM for classification; the one apparently on-topic paper (2608.13463) could not be read.
- No inspection-domain numbers for score-level fusion of DINOv2 kNN posteriors with VLM option logits.
