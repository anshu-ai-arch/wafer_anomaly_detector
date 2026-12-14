# Learning from human corrections without fine-tuning (Refine mode for the VLM defect labeler)

Evidence-level legend used on every finding:
- **[full text]** = I read the paper's HTML full text (through a fetch tool that summarises the page; numbers are from its tables).
- **[abstract]** = I read only the arXiv abstract page.
- **[snippet]** = I saw only a search-result snippet; treat as a lead, not as verified.

Not verified in this session: ProTeGi's hyperparameters (PDF unreadable), the CMVF paper body (PDF unreadable), DSPy documentation (page did not load), and the full texts of Tip-Adapter, VML, TextGrad, ExpeL, T-Few. Reflexion, CLIN, APE, PromptAgent, MIPRO paper, "DefectGPT" were not fetched at all (see Gaps).

---

## 1. Automatic prompt / instruction optimization from labeled errors (ProTeGi, OPRO, TextGrad, DSPy/MIPRO, GEPA, multimodal versions)

### Takeaway
The best-supported design for us is a GEPA/ProTeGi-style reflective loop: show the optimizer a minibatch of errors, ask for one targeted text edit, accept it only if it does not lose on that minibatch and then on a held-out set. GEPA is the only method I found with full-text evidence that it works with a small open model (Qwen3 8B: +9.6 points aggregate); OPRO-style "propose prompts from score history" is reported to fail with 7B-70B open models.

### Cited Findings
- ProTeGi (Pryzant et al., EMNLP 2023): runs minibatches through the current prompt, has the LLM write natural-language "gradients" criticising the prompt, edits the prompt in the opposite direction, and uses beam search plus bandit selection to pick candidates. Reported to improve an initial prompt "by up to 31%" on 3 NLP benchmarks plus jailbreak detection; the abstract calls the results preliminary. The abstract says the effect is to rewrite vague task descriptions into more precise annotation instructions. **[abstract]** — [arXiv 2305.03495](https://arxiv.org/abs/2305.03495)
- OPRO with small open models (Zhang et al., "Revisiting OPRO"): GSM8K accuracy, zero-shot-CoT / few-shot-CoT / OPRO: LLaMA-2-7b 24.26 / 24.87 / 29.81; Mistral 7B 37.52 / 38.13 / 32.13; LLaMA-2-13b 32.75 / 37.15 / 31.24; LLaMA-2-70b 39.35 / 48.67 / 27.98; Gemini-Pro 71.29 / 69.67 / 76.92. So OPRO was below the simple baselines for three of the four open models. **[full text]** — [arXiv 2405.10276](https://arxiv.org/html/2405.10276v2)
- Same paper: the wording of the meta-instruction alone moved LLaMA-2-13b's OPRO accuracy between 10.39% and 31.24% across four variants; the instructions it produced mostly resembled "Let's think step by step". **[full text]** — [arXiv 2405.10276](https://arxiv.org/html/2405.10276v2)
- Same paper, cost: OPRO used about 96k input and 170k output tokens and 21 hours with Gemini Pro, versus 4-5 hours for the CoT baselines (approximate, word-based counts). The authors recommend direct, clear instructions as the baseline for small models. **[full text]** — [arXiv 2405.10276](https://arxiv.org/html/2405.10276v2)
- GEPA (Genetic-Pareto reflective prompt evolution): aggregate gain over the unoptimized baseline across six benchmarks was +9.62 points with Qwen3 8B (MIPROv2: +2.61; GRPO reinforcement learning with 24,000 rollouts: +3.68) and +12.19 with GPT-4.1 Mini (MIPROv2: +5.64). **[full text, first 100k characters only]** — [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- GEPA rollout budgets with Qwen3 8B: between 1,839 and 7,051 rollouts per benchmark (e.g. PUPA 2,426; IFBench 3,593; HotpotQA 6,871). On IFBench it reached 38.61% after 678 rollouts, above GRPO's 35.88% at 24,000. The paper notes most of the budget goes to validation, not to proposing edits. **[full text, partial]** — [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- GEPA acceptance rule: a mutated candidate is first run on a minibatch; only if its minibatch score beats its parent's is it evaluated on the full validation ("Pareto") set and added to the pool. **[full text, partial]** — [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- GEPA: instruction-only prompts had a smaller validation-to-test gap than few-shot-optimized prompts and were up to 9.2x shorter than MIPROv2's. For MIPROv2 itself, adding demonstrations still helped (+5.64 with demos vs +4.11 instruction-only on GPT-4.1 Mini). **[full text, partial]** — [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- TextGrad: "automatic differentiation via text", backpropagating LLM feedback through a compound system with PyTorch-like syntax. Abstract numbers: GPT-4o zero-shot on Google-Proof QA 51% to 55%; about 20% relative gain on LeetCode-Hard. No small-model evidence in the abstract. **[abstract]** — [arXiv 2406.07496](https://arxiv.org/abs/2406.07496)
- Multimodal versions (all leads, not verified): CMVF ("Are Prompt Optimizers Blind?", 2026) has an optimizer look at the failed images and summarise recurring visual blind spots into a rewritten text prompt, with no extra calls at test time; MPO (2025) jointly optimizes text and non-text prompt parts; ProAPO (CVPR 2025) evolves class-specific descriptions for visual classification in a one-shot setting over 13 datasets; IPO (2024) has an LLM propose prompts stored with their scores. **[snippet]** — [CMVF arXiv 2607.24354](https://arxiv.org/pdf/2607.24354), [MPO arXiv 2510.09201](https://arxiv.org/html/2510.09201v2), [ProAPO arXiv 2502.19844](https://arxiv.org/html/2502.19844v3), [IPO arXiv 2410.15397](https://arxiv.org/html/2410.15397v1)

### Inferences
- For a 4B optimizer, avoid OPRO-style free search over whole prompts. Constrain the optimizer to one small structured edit per step (add / tighten / delete one criterion or one look-alike rule in one Defect Card), which is what ProTeGi and GEPA do in spirit and what the guideline-refinement paper in section 2 does explicitly.
- GEPA's Qwen3 8B result is on text tasks with an 8B model; whether a 4B VLM can write useful edits about images it itself misread is untested in what I read. The engineer's correction (and ideally a one-line reason) is a stronger "gradient" than the model's own reflection, so the proof of concept should feed the human reason into the edit prompt.
- Budget arithmetic for our setting: with a 100-image calibration set, each accepted-candidate check costs 100 VLM calls; GEPA-scale budgets (about 2,000-7,000 rollouts) would be hours on T4s. A minibatch gate (10-20 affected images first, full calib set only for survivors) is needed to keep this practical.
- Libraries (DSPy, TextGrad, GEPA) are text-first; with a local transformers VLM and image inputs, writing the roughly 100-line loop directly is likely simpler than adapting them.

### Gaps
- ProTeGi's exact settings (minibatch size, beam width, steps, API-call budget, whether performance peaks after a few steps) could not be read; the PDF did not parse. Do not quote such numbers from these notes.
- CMVF body could not be read, so its gains and the optimizer model sizes are unknown to me.
- DSPy's recommended data sizes and MIPROv2 trial budgets were not retrieved (docs page did not load). APE and PromptAgent were not researched.
- I found no paper that runs any of these optimizers with a 4B open VLM as both task model and optimizer.

---

## 2. Editing natural-language class definitions / rules from errors (verbalized ML, guideline refinement, reflection memories)

### Takeaway
The simplest loop with published evidence is: group errors by (true class, predicted class), take the most frequent group, have the LLM explain the pattern by contrasting errors with verified correct cases, write ONE IF/THEN rule with a negative constraint, insert it, and keep it only if the dev score improves. Reported gains are real but small (+0.01 to +0.06 F1) and a 10-item dev set was explicitly found too unstable.

### Cited Findings
- "Refining and Reusing Annotation Guidelines for LLM Annotation" (2026): per iteration, (1) annotate a 10-document dev set, (2) score against gold, (3) stop at F1 of 0.9 or discard the last refinement if F1 did not improve, (4) categorise errors and group by gold-predicted label pair, target the most frequent group, (5) LLM contrasts error cases with verified true positives and writes one pattern insight, (6) LLM writes one general IF/THEN rule with a negative constraint, (7) LLM inserts it into the guideline, with verified true positives supplied as checks so known-correct cases are not flipped. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809)
- Same paper, gains (strict F1, 100-document test set): writing guidelines at all gave the big jump (e.g. NCBI GPT-5 0.46 to 0.73); refinement added +0.01 to +0.03 in most cells and +0.06 in the best one (BioRED GPT-5 0.76 to 0.82). Gains were statistically significant for Gemini on all three datasets, not significant for DeepSeek. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809)
- Same paper, failure mode: refinement rebalanced precision and recall rather than improving monotonically; a new rule fixed misses but created new false positives. The authors say the 10-document set is prone to selection bias and the stopping metric is unstable at that size. Models were frontier reasoning models (GPT-5, Gemini 2.5 Pro, DeepSeek reasoner), not small ones. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809)
- Verbalized Machine Learning (Xiao et al., TMLR): treats the prompt text as the model's parameters; a "learner" LLM predicts and an "optimizer" LLM rewrites the text, explaining each update. The abstract claims easy encoding of prior knowledge and interpretable updates but gives no numbers. **[abstract]** — [arXiv 2406.04344](https://arxiv.org/abs/2406.04344)
- ExpeL: an agent distills natural-language insights from training-task experiences and recalls insights plus relevant past experiences at inference, with no parameter updates; abstract reports consistent improvement as experiences accumulate, no numbers. **[abstract]** — [arXiv 2308.10144](https://arxiv.org/abs/2308.10144)
- Codebook work treats disagreement as information about the definition: one paper infers "thinking traces" from human labels to synthesise a more explicit codebook, improving LLM-human agreement; another uses cross-model disagreement to target expert effort in codebook revision; an audit paper notes LLMs rely on the written codebook far more than human coders do. **[snippet]** — [arXiv 2510.25860](https://arxiv.org/html/2510.25860v2), [arXiv 2609.26926](https://arxiv.org/pdf/2609.26926), [arXiv 2611.08846](https://arxiv.org/pdf/2611.08846)
- Industrial prompting without retraining: PB-IAD reports that injecting expert knowledge (task instructions, class context, normalcy rules, reference images) through the prompt improved accuracy, and that new anomaly definitions need only a prompt-template change. **[snippet]** — [arXiv 2508.14504](https://arxiv.org/pdf/2508.14504)

### Inferences
- Our Defect Cards already have the right shape (criteria plus look-alike rules) for this loop: a confusion pair (A mistaken for B) maps directly to a look-alike rule on card A and/or B. An edit can be a JSON patch on one field, which makes diffs small and reviewable.
- Because reported text-refinement gains are a few points and can trade precision for recall, per-class metrics (not just overall accuracy) must be in the acceptance test.
- ExpeL's two stores (general insights plus retrievable specific cases) correspond to our two levers: card text edits and corrected example images.

### Gaps
- I found no paper named "DefectGPT" with a correction loop; no reliable source located.
- Reflexion and CLIN were not fetched; no claims made about them.
- VML's image-classification experiments and numbers were not verified (abstract only).
- No evidence found for rule-editing loops driven by a 4B model.

---

## 3. Memory-based alternatives (corrected images as retrievable examples / hard negatives, kNN, Tip-Adapter)

### Takeaway
Adding a corrected image to the retrievable reference pool is the cheapest, most local and most reversible update, and retrieval has industrial evidence; but small open VLMs do not reliably benefit from more in-context images, so the memory may pay off more through a vision-only kNN/cache score than through extra images in the prompt.

### Cited Findings
- Tip-Adapter: builds a key-value cache from the few-shot training set and updates CLIP's predictions by feature retrieval with no training; reported comparable to trained methods across 11 datasets, and fine-tuning the cache reaches state of the art on ImageNet with 10x fewer epochs. **[abstract]** — [arXiv 2207.09519](https://arxiv.org/abs/2207.09519)
- Retrieval for industrial defects (KIT, gear wheels, CCPT 2026): RAG raised defect detection accuracy to 95.83% and improved fine-grained classification by up to 63.94% for some rare defect types; compared text-based, image-based and self-reflective retrieval; baseline MLLMs already did reasonably well. **[snippet / repository abstract; baseline numbers not seen]** — [KIT repository](https://publikationen.bibliothek.kit.edu/1000193853)
- Many-shot multimodal ICL: GPT-4o and Gemini 1.5 Pro improved substantially with up to almost 2,000 demonstrations on 14 datasets, but open-weights Llama 3.2-Vision did not benefit from demonstrations. **[abstract]** — [arXiv 2405.09798](https://arxiv.org/abs/2405.09798)
- With 7B open VLMs, 4-shot ICL was often worse than zero-shot: e.g. EuroSAT 66.5 to 47.1 (LLaVA-OneVision-7B) and 54.7 to 29.4 (Qwen2-VL-7B); it helped on VLGuard (31.4 to 35.0; 26.9 to 52.9). **[full text]** — [arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)
- Prompt fragility: for radio-galaxy classification with VLMs, performance varied sharply with superficial changes such as layout, ordering of examples, or temperature. **[abstract]** — [arXiv 2509.02615](https://arxiv.org/abs/2509.02615)
- Label noise in demonstrations: ICL on classification is reported as fairly robust to noisy demonstration labels, whereas generation tasks degrade significantly; one paper proposes using a small clean subset to make noisy-label ICL more robust. **[snippet]** — [arXiv 2404.18191](https://arxiv.org/abs/2404.18191), [arXiv 2405.17264](https://arxiv.org/html/2405.17264v1), [arXiv 2411.19581](https://arxiv.org/html/2411.19581v1)

### Inferences
- Memory vs text edit: a new example only affects queries that retrieve it (local, low regression risk, trivially removable); a card edit affects every image of that class (global, higher gain and higher regression risk). A sensible default is "single correction goes to memory; three or more corrections with the same confusion pair trigger a card-edit proposal".
- To control growth and imbalance: keep the per-class cap on shown examples (we already show 1-5), cap the pool per class, deduplicate by DINOv2 similarity, and store provenance (who corrected, when, version) so a bad example can be pulled.
- Hard negatives: storing "looks like A but is B" images and retrieving them as contrast examples is the image-side equivalent of a look-alike rule. I did not find a paper measuring this for VLM prompts.
- A Tip-Adapter-style cache over DINOv2 features of all corrected images gives a second, training-free prediction that can be blended with or checked against the VLM's letter logits; it scales to many examples without lengthening the prompt.

### Gaps
- No head-to-head comparison found between "add corrected example" and "edit class text" for a VLM labeler.
- Nothing found on class imbalance in the demonstration pool or on example-set growth limits for VLM prompts.
- Tip-Adapter's exact 16-shot numbers were not retrieved; it is CLIP-based, and transfer to DINOv2 features is my assumption.

---

## 4. Light training on top of a frozen VLM (probes, calibration heads, few-shot LoRA/QLoRA)

### Takeaway
A training-free or near-training-free classifier on frozen VLM internal features (class centroids or a linear probe, about 20 labeled examples per class) matched or beat LoRA fine-tuning in the one direct comparison I read, and LoRA showed task overfitting; this is the strongest "light training" option for a proof of concept.

### Cited Findings
- Sparse Attention Vectors (Mitra et al., ICCV 2025): take last-token attention-head outputs of a frozen 7B VLM, score heads with a class-centroid classifier using about 20 labeled examples per class, keep the top 20 heads, majority vote. No gradient training. **[full text]** — [arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)
- Same paper, accuracy zero-shot / LoRA / SAVs: LLaVA-OV EuroSAT 66.5 / 85.0 / 86.7; MHaluBench 34.7 / 78.3 / 80.8; VLGuard 31.4 / 90.0 / 94.3; Qwen2-VL-7B EuroSAT 54.7 / 72.9 / 79.9; VLGuard 26.9 / 87.7 / 96.0. **[full text]** — [arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)
- Same paper: on the same features, a linear probe was comparable to class centroids (MHaluBench 82.5 vs 80.8; EuroSAT 83.1 vs 86.7; NaturalBench 32.9 vs 35.1); kNN was much weaker (53.0; 78.1; 11.0). **[full text]** — [arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)
- Same paper, LoRA overfitting: LoRA weights trained on VLGuard gave 34.1 on MHaluBench (zero-shot 34.7), described as overfitting to the fine-tuned task, while SAVs from VLGuard transferred (55.3). Note: the paper's "+7% over LoRA" headline looks larger than its own table gaps (about +3 to +5). **[full text]** — [arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)
- "Why are VLMs bad at image classification": the information needed for classification is encoded in the VLM's latent space but needs enough training data to be decoded; class performance tracks class frequency in training. **[abstract]** — [arXiv 2405.18415](https://arxiv.org/abs/2405.18415)
- LoRA on a domain task: a LoRA-tuned Qwen-VL (about 15M trainable parameters) reached 3% error on radio-galaxy classification, near state of the art. **[abstract]** — [arXiv 2509.02615](https://arxiv.org/abs/2509.02615). Search snippets for the same paper say LoRA struggled with very few labels, caught up with a ResNet baseline at around 145 labels, and was sensitive to train/test prompt mismatch. **[snippet]** — [arXiv 2509.02615](https://arxiv.org/pdf/2509.02615)
- Few-shot fine-tuning vs ICL in text models: Mosbach et al. find both generalize similarly out of domain with large variation depending on model size and number of examples (models from 125M to 30B). T-Few claims parameter-efficient fine-tuning is more accurate and much cheaper than few-shot ICL. **[abstract for both]** — [arXiv 2305.16938](https://arxiv.org/abs/2305.16938), [arXiv 2205.05638](https://arxiv.org/abs/2205.05638)
- A medical-VQA probe paper reports that a linear classifier on frozen per-layer VLM representations predicts multiple-choice answers and that free-text generation has an answer-position bias of up to 10 points. **[snippet]** — [ACL Anthology 2026.findings-emnlp.1320](https://aclanthology.org/2026.findings-emnlp.1320.pdf)
- QLoRA mechanics (4-bit frozen base, train only adapters) are documented for small VLMs in Google's Gemma vision guide. **[snippet]** — [Gemma QLoRA guide](https://ai.google.dev/gemma/docs/core/huggingface_vision_finetune_qlora)

### Inferences
- For us: cache the last-token hidden state (or selected head outputs) from the letter-answer forward pass we already run, and fit class centroids or logistic regression on ref plus corrected images. Retraining takes seconds on CPU, is deterministic, is versionable as a small file, and each new correction is just one more row.
- A probe gives no explanation and bypasses the Defect Cards, so it fits best as a second opinion / calibrator and as a disagreement signal for active learning (section 6), not as a replacement for the card-based answer.
- Position bias of up to 10 points suggests shuffling option letters (or averaging over permutations) when measuring whether an edit helped, otherwise edit effects can be confounded.
- QLoRA of a 4B VLM on a 16 GB T4 is plausibly feasible in memory terms (4-bit base plus adapters) but I found no measured report; given the overfitting and prompt-mismatch evidence and roughly 100+ labels needed in the one lead I have, it is a poor fit for a few-correction Refine loop.

### Gaps
- No T4 / 16 GB measurement of QLoRA on a roughly 4B VLM was found; feasibility is my estimate, not a sourced fact.
- No source read on logit-calibration heads (temperature / bias per class) specifically for VLM option-letter logits.
- All probe/SAV numbers are for 7B models on general benchmarks; nothing on defect images or 4B models.

---

## 5. Safeguards (held-out acceptance, regression tests, versioning, approval, contradictions, sample sizes)

### Takeaway
Every method with evidence gates edits on held-out data and rolls back otherwise, and the one paper that used a tiny (10-item) gate reported it as unstable; with our set sizes, only changes of several points are detectable, so the gate should be "no regressions on a frozen set plus fixes the cases that motivated it", with human approval of the diff.

### Cited Findings
- Accept-only-if-better with rollback is the standard: the guideline-refinement loop discards a refinement that does not improve dev F1; GEPA requires a minibatch win before spending the full validation evaluation. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809), [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- Regression checks inside the edit step: verified true positives are given to the editing LLM so the revision does not flip known-correct cases. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809)
- Small gates are noisy: a 10-document dev set was reported as prone to selection bias with unstable stopping metrics; new rules shifted errors from misses to false positives. **[full text]** — [arXiv 2605.20809](https://arxiv.org/html/2605.20809)
- Optimizer noise: with a small model, changing only the meta-prompt wording moved results by about 20 points (10.39% to 31.24%), so a single run of an edit proposal is not reliable evidence. **[full text]** — [arXiv 2405.10276](https://arxiv.org/html/2405.10276v2)
- Instruction-only edits generalised better (smaller validation-test gap) than optimized few-shot demos. **[full text, partial]** — [arXiv 2507.19457](https://arxiv.org/html/2507.19457)
- Evaluation noise: VLM outputs changed sharply with example ordering and layout. **[abstract]** — [arXiv 2509.02615](https://arxiv.org/abs/2509.02615)
- Disagreement signals definition ambiguity rather than noise to average away (codebook literature). **[snippet]** — [arXiv 2609.26926](https://arxiv.org/pdf/2609.26926)

### Inferences
- Split roles: use calib as the acceptance set for edits, keep test untouched for a final report per version; otherwise repeated accept/reject decisions overfit calib (my reasoning; GEPA's separate Pareto set is the analogue).
- Statistics (my own arithmetic, not from a source): compare old vs new version on the same images with a paired sign / McNemar test on discordant images. If the new version fixes n images and breaks none, two-sided p = 2 x 0.5^n, so at least 6 fixed-and-none-broken are needed for p < 0.05 (p = 0.031); 5 gives 0.0625. For unpaired reporting, at 90% accuracy on 200 images the 95% interval is about plus or minus 4.2 points, so +1 to +3 point gains (the size reported for text refinement) are not distinguishable on a few hundred images.
- Practical gate for a proof of concept: (a) the edit fixes at least k of the motivating corrections (e.g. 2 of 3) when re-run; (b) zero or at most one newly broken image on the frozen regression set, with any broken image shown to the engineer; (c) per-class recall does not drop for any class; (d) engineer approves a readable diff.
- Versioning: store cards, example pool and any probe as content-hashed files with a changelog entry (motivating corrections, before/after metrics, approver); rollback is then just re-pointing to the previous version. Keeping Defect Cards as JSON in git gives diffs for free.
- Contradictory corrections: before acting on a correction, retrieve nearest neighbours by DINOv2 among reference and previously corrected images; if a near-duplicate carries a different human label, flag both to the engineer instead of learning from either. Also flag when a proposed rule negates an existing criterion on the same card.
- Minimum evidence before a global (card) edit: one correction is an anecdote and should only become a memory example; require a repeated confusion pattern (e.g. 3 or more) before proposing text changes.

### Gaps
- I found no source giving a rule for how many corrections justify a prompt edit; the thresholds above are my suggestions.
- No source read on prompt versioning / regression-test tooling specifically; the design above is standard engineering practice, uncited.
- No source found on automatic detection of contradictory human corrections in a VLM labeling loop.

---

## 6. Active learning: which images to send to the engineer first

### Takeaway
Disagreement between a VLM-type model and a vision-only model on frozen DINOv2 features is a published acquisition signal (CCMA), combined with entropy and a diversity step; raw VLM confidence alone is reported as risky because the model can be confidently wrong.

### Cited Findings
- Conformal Cross-Modal Acquisition (CVPR 2026 Findings): teacher = frozen CLIP ViT-L/14, student = linear probe on frozen DINOv2; cluster the pool, conformally calibrate both models, score samples by Jensen-Shannon divergence between the two models' conformal sets mixed with student entropy, then an uncertainty-weighted coverage step for diversity. **[full text, first 100k characters]** — [arXiv 2603.23159](https://arxiv.org/html/2603.23159)
- Same paper, results: only method to reach 90% on Food101 with fewer than 1.8K labels and 80% on DomainNet-Real with fewer than 2K labels; but the final-round gain over BADGE on CIFAR100 was only +0.3 points (91.6 vs 91.3). The teacher helps most while teacher-student disagreement persists; where the student quickly aligns with the teacher, coverage-based methods do better later. **[full text, partial]** — [arXiv 2603.23159](https://arxiv.org/html/2603.23159)
- Active learning for VLMs (Safaei and Patel, 2024): calibrates predicted entropy, combines self-uncertainty with neighbour-aware uncertainty, and uses uncertainty-weighted clustering for diverse selection. **[snippet]** — [arXiv 2410.22187](https://arxiv.org/html/2410.22187v1)
- A medical-imaging paper warns that naively using VLM scores for active learning fills the labeled set with confidently wrong samples, and separates "vacuity" (knowledge gaps) from "dissonance" (decision conflicts). **[snippet]** — [arXiv 2602.18867](https://arxiv.org/pdf/2602.18867)
- Cross-model disagreement used to target expert effort in codebook revision for LLM annotation. **[snippet]** — [arXiv 2609.26926](https://arxiv.org/pdf/2609.26926)

### Inferences
- A few-line priority score for our system: (1) VLM letter differs from the DINOv2 kNN / probe label (highest priority, catches confident errors); (2) low margin between top-2 letter logits; (3) the written explanation marks a criterion of the chosen class as failed or contradicts the chosen letter; then pick the top items while spreading across DINOv2 clusters and classes so one engineer session covers several confusion pairs.
- Because calibration matters in both published methods, use the calib split to set thresholds on the logit margin rather than trusting raw confidence.
- Criterion-check failure as an acquisition signal is my proposal; I found no paper testing it.

### Gaps
- All evidence is for CLIP/DINOv2 classifier training with hundreds to thousands of labels, not for choosing a few dozen corrections to refine prompts; label budgets at our scale are untested.
- No source found on explanation-consistency checks as an active-learning signal.

---

## Cross-cutting design sketch for the proof of concept (inference, built from the findings above)

### Takeaway
A three-lever Refine mode, ordered by risk, fits in a few hundred lines: memory first, card edit second, probe as second opinion; every change is a versioned, gated, human-approved diff.

### Cited Findings
- The supporting evidence is the accept-if-better loop ([arXiv 2605.20809](https://arxiv.org/html/2605.20809)), minibatch-then-full gating with a small open model ([arXiv 2507.19457](https://arxiv.org/html/2507.19457)), the failure of unconstrained optimization with small models ([arXiv 2405.10276](https://arxiv.org/html/2405.10276v2)), and frozen-feature classifiers beating LoRA with about 20 examples per class ([arXiv 2412.00142](https://arxiv.org/html/2412.00142v3)).

### Inferences
- Step 1, queue: rank unlabeled images by the section 6 score; engineer corrects label and optionally types a one-line reason.
- Step 2, contradiction check: nearest-neighbour lookup against existing human labels; conflicts go back to the engineer.
- Step 3, memory update: add the corrected image to the reference pool (tagged as hard negative for the wrongly predicted class), respecting per-class caps.
- Step 4, card-edit proposal (only when 3 or more corrections share a confusion pair): prompt the VLM with the two cards, the error images, 2-3 correctly handled images, and the engineer's reasons; ask for exactly one JSON patch (one criterion or look-alike rule). Generate 2-3 candidates since small-model proposals are noisy.
- Step 5, gate: re-run motivating cases, then the frozen calib set; apply the acceptance rules in section 5; show diff plus before/after confusion matrix; engineer approves or rejects.
- Step 6, version: write new card/pool version with changelog; test split evaluated only per released version.
- Optional step 7: refit a centroid / logistic probe on cached hidden states after each session and log its agreement with the VLM.

### Gaps
- This combined design is not taken from any single paper and has not been evaluated; the ordering by risk is my judgement.
