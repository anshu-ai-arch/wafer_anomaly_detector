# Academic prior work: VLMs / MLLMs / CLIP applied to semiconductor defect images (2022 - Dec 2026)

Verification legend used throughout:
- **[OPENED]** = I opened the paper full text (arXiv HTML or PDF) and the numbers below come from it.
- **[ABSTRACT ONLY]** = I only reached the abstract / metadata (arXiv abs page, Crossref, Semantic Scholar API, university repository). Full text not read; details beyond the abstract are unknown.
- **[UNVERIFIED LEAD]** = seen only in a search snippet or another paper's reference list. Do not cite as fact without checking.
- Vendor blogs are marked **[VENDOR, NOT PEER-REVIEWED]**.

Search coverage: arXiv, IEEE Xplore (pages returned empty to my fetcher), SPIE Digital Library (blocked; abstracts recovered via Crossref / Semantic Scholar), CEUR-WS, BMVC, PMC, ScienceDirect (403), vendor blogs. About 25 search queries. No ASMC or IEEE TSM paper using a VLM/MLLM was found (see Gaps).

---

## Key Question 1: Which papers use VLMs/MLLMs/CLIP for SEM defect classification or wafer map pattern classification, and what accuracy did they get zero-shot vs few-shot vs fine-tuned?

### Takeaway
The literature is small (roughly 15 real entries) and splits into (a) wafer-bin-map work on public WM-811K / MixedWM38, where off-the-shelf VLMs are at or near chance zero-shot (11-30% on 8-9 classes) but reach about 94-97% after fine-tuning or about 81-94% with heavy prompt/visual engineering on a reduced 6-class problem, and (b) SEM-image work, which is almost entirely on small proprietary datasets (Zhejiang Univ. SEM-CLIP / FabGPT, LDU-Bench) where few-shot CLIP adaptation gets about 84% 7-class accuracy at 10-shot and frontier MLLMs score only 0.20-0.41 macro-F1 on fine-grained morphology naming. No paper reports a general-purpose MLLM doing accurate zero-shot fine-grained SEM defect-type classification.

### Cited Findings

#### A. Wafer map (WM-811K / MixedWM38 / WMPR) papers

**A1. Zero-Shot Multi-Class Wafer Map Classification with Rule-Ordered Prompts for Large Multimodal Models** [OPENED]
- Tianjian Cao, Jun Tao (Fudan University). arXiv:2610.35080, submitted 26 Oct 2026. Preprint, no venue stated. — [arXiv abs](https://arxiv.org/abs/2610.35080), [arXiv HTML](https://arxiv.org/html/2610.35080)
- Model: frozen `gpt-4o-2024-08-06` via API, temperature 0.1, one query per map. No training, no fine-tuning, no few-shot examples. — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Data: public. Mixed-WM38 subset of 6,866 maps and WM811K subset of 9,000 maps; classes collapsed to six (Center, Donut, Edge [Edge-Loc+Edge-Ring merged], Local, Random, Scratch). Near-full, None and mixed-type classes are not evaluated. — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Method: (i) visual preprocessing: 8-connectivity connected-component highlighting of failed-die regions (Raw vs Single-region K=1 vs Multi-region K=5); (ii) per-class structured text rules (morphology, spatial anchor, exclusion condition); (iii) a fixed rule-presentation order Donut >> Scratch >> Edge >> Random >> Center >> Local. — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Numbers, Mixed-WM38 (overall / macro accuracy): Raw image 37.5 / 44.6; class-names-only prompt 63.6 / 58.2; Single-region 93.3 / 92.4; Multi-region 93.8 / 92.9. — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Numbers, WM811K (overall / macro): Raw 43.7 / 58.7; Single 80.1 / 76.7; Multi 81.3 / 79.1. — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Rule-order sensitivity: eight alternative rule orders give 90.1-91.9% overall vs 93.8% for the chosen order; changes are non-uniform per class (e.g. "Random-last" raises Random to 86.5% but lowers Edge to 85.5%). — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Limitations stated: WM811K trails Mixed-WM38 by 12.5 points (variable map sizes, fragmented/ambiguous patterns); Donut confused with Local/Center, Edge with Scratch/Local; Random is the weakest class (78.5%); rule order is "instruction-level bias", not a deterministic priority; single query per map so run-to-run variance is uncharacterized; 0.5-1 s per image API latency and cost; no comparison against supervised CNN/ViT or against other MLLMs. Code release: not mentioned. — [arXiv HTML](https://arxiv.org/html/2610.35080)

**A2. DefectGPT: Towards Multi-Class Defect Detection with Limited Electrical Samples** [OPENED, PDF]
- Zhuoyi Lin, Kaixin Xu, Aye Phyu Phyu Aung, J. Senthilnath (I2R, A*STAR Singapore); Wen Qiu, Bernice Zee, Jiann Min Chin (Device Analysis Lab, AMD Singapore). BMVC 2025. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Model: GPT-4o, prompted (no weight updates). Method: GPT-4o first generates textual defect descriptions per class, then "hypothesis-first learning" (HFL), an in-context technique where the model predicts, receives yes/no feedback, and writes a self-reflection that refines the class descriptions. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Data: (1) MFI (magnetic field imaging of power-short vs signal-short, synthesized by a physics-informed diffusion model trained on limited experimental semiconductor data); (2) "WaferMap" = public MixedWM38 restricted to 1 normal + 8 single-defect classes; 5 training samples per class (45 images), 100 test images per class (900 total). — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- WaferMap 9-class Top-1 accuracy / Macro-F1: CLIP 30.33 / 19.19; CuPL 30.22 / 18.75; LLaVA 12.90 / 8.16; Phi-3.5 zero-shot 11.11 / 2.22; Phi-3.5 few-shot 11.11 / 2.22; GPT-4o zero-shot 20.70 / 12.14; GPT-4o few-shot 48.78 / 48.33; DefectGPT 67.11 / 62.52. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- MFI 2-class Top-1: CLIP 50.00; LLaVA 52.50; GPT-4o zero-shot 61.67; GPT-4o few-shot 82.50; DefectGPT 97.50. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Shot scaling: performance improves markedly from 1-shot to 2-shot; 2-shot gives the best F1 on both datasets; 3-5 shots give inconsistent and occasionally declining results. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Limitations: single-label only (multi-label/mixed-type left to future work); no supervised CNN/ViT baseline; authors state CLIP, CuPL, LLaVA and Phi-3.5 "perform adequately on the MFI dataset but show substantial performance degradation on the more complex multi-class WaferMap dataset". No code link found in the PDF text. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)

**A3. GenAI or not GenAI? Comparing AI methodologies to solve Defect Wafer Map Classification Problem** [OPENED, PDF]
- Carla Battiato, Francesco Lanza, Filippo L.M. Milotta, Alessandro Orofino, Rosetta Rizzo (STMicroelectronics, Catania). Workshop paper at AIxIA 2024 (23rd Int. Conf. of the Italian Association for AI, Nov 25-28 2024), CEUR-WS Vol-3923. — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Model: PaliGemma-3b (pt-224, pt-448, pt-896), fine-tuned with PEFT / QLoRA. Baselines: VGG16, ResNet, SimpleNet (DL); XGBoost, LightGBM, logistic regression, random forest, decision tree on hand-crafted features (ML). — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Data: public WM811K labeled-defect portion (25,519 maps, 8 defect classes) and "WMPR" (7,015 single-defect maps, 51x51); 60/20/20 split. — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Numbers (best-fold F1): WM811K: PaliGemma-224 94.42, VGG16 91.85, ResNet 91.53, XGBoost 91.91. WMPR: PaliGemma-896 99.46, ResNet 99.05, XGBoost 99.28. — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Training cost: PaliGemma fine-tuning took about 25 h (224px) to about 120 h (896px) on WM811K, versus about 22-41 min for the CNNs and minutes for ML models. Input resolution (224 / 448 / 896) made essentially no difference (94.21 / 94.15 / 94.17 mean F1). — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Failure modes: Near-full often confused with Random; Donut and Scratch hard on WM811K; Edge-Ring vs Edge-Loc confused on WMPR. No zero-shot PaliGemma number is reported. No code link seen. — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)

**A4. NVIDIA Cosmos Reason 1 wafer-map post-training recipe** [OPENED] [VENDOR, NOT PEER-REVIEWED]
- Anita Chiu, Tim Lin (NVIDIA), Cosmos Cookbook, 12 Dec 2025. Model: Cosmos-Reason1-7B VLM, supervised fine-tuning on image-question-answer pairs in LLaVA format. Data: WM-811K, 800 training images (100 per class, 8 classes), 160 test images (20 per class). — [Cosmos Cookbook recipe](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html)
- Numbers: zero-shot accuracy 14.37% (chance for 8 classes is 12.5%); fine-tuned 96.8%. — [Cosmos Cookbook recipe](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html)
- Companion blog (16 Dec 2025; Tim Lin, HJ Chen, Po Chun Lai, Yiyi Wang, Anita Chiu) repeats "zero-shot levels to over 96%" and also describes NV-DINOv2 for die-level optical / e-beam images; it says VLM potential for die-level inspection requires "further training" (not demonstrated). Code/recipes are public (cosmos-reason1, cosmos-rl repos). — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/)

**A5. SemiFA: An Agentic Multi-Modal Framework for Autonomous Semiconductor Failure Analysis Report Generation** [OPENED]
- Shivam Chand Kaushik (IIT Jodhpur). arXiv:2604.13236, 14 Apr 2026. Preprint. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- The VLM (LLaVA-1.6 7B, 4-bit) does NOT classify; a frozen DINOv2-base + MLP head classifies, and LLaVA writes morphology descriptions, root-cause hypotheses, severity and recipe advice. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Data: SemiFA-930 (public, Hugging Face), 930 image-text pairs, 9 classes: 318 synthetic maps + 572 WM-811K + 40 MixedWM38; 790 train / 140 val. No real fab images. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Classification numbers on 140 val images: DINOv2+MLP 92.1% accuracy (macro-F1 0.917; another table says 90.0% / 0.898); fine-tuned ResNet-50 82.9%; **CLIP ViT-B/32 zero-shot 20.7%** (chance 11.1%). — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Code and data are released: github.com/Shivamckaushik/SemiFA and huggingface.co/datasets/ShivamChand/SemiFA-930. — [arXiv HTML](https://arxiv.org/html/2604.13236)

**A6. WaferSAGE: LLM-Powered Wafer Defect Analysis via Synthetic Data Generation and Rubric-Guided Reinforcement Learning** [OPENED]
- Ke Xu (East China Univ. of Science and Technology; Shanghai Huahong Grace Semiconductor). arXiv:2604.27629, 30 Apr 2026. Preprint. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)
- Task: wafer-map VQA (spatial distribution, morphology, root cause), not closed-set classification accuracy. Student models Qwen3-VL-4B / 8B, LoRA SFT (r=16) then RL (GRPO/"GSPO"); teacher data from Gemini 3 Flash descriptions, DeepSeek-V3.2 rubric conversion, GPT-5-mini as judge; about 29K synthetic training examples from WM811K + MixedWM38. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)
- LLM-judge score (1-10) on a 31-map / 186-question test set: Gemini-3-Flash 7.149; Qwen3-4B-RL 6.493; Qwen3-4B-SFT 6.484; Qwen3.5-plus 6.224; Gemini-3.1-pro-preview 6.103; gpt5-mini 5.790; Gemma-3-27B 4.918; GLM-4.6V 4.750; base Qwen3-VL-4B zero-shot 3.780. SFT gives about +2.5 over base; RL adds only +0.009. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)
- Error breakdown of the fine-tuned 4B model: over-specificity 23%, missed subtle patterns 19%, incorrect root cause 15%, hallucinated position 12%. Dataset released at huggingface.co/datasets/Niraya666/wafermap-vqa-2602; no code repo mentioned. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)
- Internal inconsistencies I noticed in the paper: rule-metric vs judge correlation is reported as Spearman 0.2861 in one section and 0.054 in another; RL algorithm named GSPO in the abstract and GRPO in the appendix; test set is only 31 wafer maps. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)

**A7. WamGLM: A multimodal large-scale language model for wafer map defect information in-depth query through multi-turn dialogue based on prototypical supervised contrastive learning** [ABSTRACT ONLY]
- Shulong Gu, Zihao Lei, Guangrui Wen, Quanning Xu, Zhaojun Steven Li, Xuefeng Chen, Chunsheng Yang (Xi'an Jiaotong University; Western New England University; Guangzhou University). Applied Soft Computing vol. 185, article 113962, Dec 2025. DOI 10.1016/j.asoc.2025.113962. — [XJTU repository page](https://scholar.xjtu.edu.cn/zh/publications/wamglm-a-multimodal-large-scale-language-model-for-wafer-map-defe/)
- Per the abstract: end-to-end MLLM (vision encoder linked to an LLM by cross-modal alignment) for "wafer map defect information query"; builds WaferMapVMQA, described as the first large-scale multi-turn dialogue dataset for wafer-map defects, generated by LLM-to-LLM interaction; two-stage training (visual fine-tuning with prototypical supervised contrastive learning, then language fine-tuning). Abstract says code is on GitHub; abstract contains no numeric results. — [XJTU repository page](https://scholar.xjtu.edu.cn/zh/publications/wamglm-a-multimodal-large-scale-language-model-for-wafer-map-defe/)
- The ScienceDirect page returned HTTP 403 to me, so accuracy numbers, base LLM and dataset size are unverified. — [ScienceDirect (403)](https://www.sciencedirect.com/science/article/abs/pii/S156849462501275X)

**A8. YOLO-LA: Prototype-Based Vision-Language Alignment for Silicon Wafer Defect Pattern Detection** [OPENED]
- Ziyue Wang, Weikang Fang et al. (Jianghan University; HUST; Univ. of Maryland). Micromachines 17(1):67, published online 31 Dec 2025. — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/)
- Not a generative VLM and not CLIP: frozen YOLO backbone + frozen sentence text encoder (MiniLM-L6-v2) with a trainable MLP projecting image features to text-prototype space; cosine-similarity classification. WM-811K, 25,519 labeled defect maps, 8 classes, 80:20 split. — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/)
- Numbers: YOLOv10-N baseline 83.50% vs YOLO-LA 85.75% accuracy (gains of +0.39 to +2.25 points across backbones; macro-F1 only about 51-52%). Short "base" prompts beat detailed class descriptions (84.44% vs lower). Misclassifications attributed to very small effective resolution (about 26x26). Zero-/few-shot is listed as future work. No code. — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/)

#### B. SEM / lithography / e-beam image papers

**B1. SEM-CLIP: Precise Few-Shot Learning for Nanoscale Defect Detection in Scanning Electron Microscope Image** [OPENED]
- Qian Jin, Yuqi Jiang, Xudong Lu, Yumeng Liu, Yining Chen, Dawei Gao, Qi Sun, Cheng Zhuo (Zhejiang University). ICCAD 2024; arXiv:2502.14884. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- Model: CLIP ViT-B/16+ (LAION-400M) with an added dual-path "VV attention" branch, a fine-tuned transformation layer and a classification head; text prompts enriched with expert knowledge. Few-shot fine-tuning, not zero-shot. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- Data: proprietary in-house set from a 12-inch 55 nm CMOS line: 1,332 grayscale SEM images (226 good, 1,106 defective); six defect classes (bridge 59, copper residue 141, hole 230, infilm 77, particle 455, scratch 144). — [arXiv HTML](https://arxiv.org/html/2502.14884)
- 10-shot 7-class classification: SEM-CLIP accuracy 83.7 / F1 84.4, vs ViT 81.2 / 78.9, ResNet101 71.4 / 70.2, EfficientNet 78.5 / 81.6 (ImageNet-21K-pretrained baselines). Classification is only reported at 10-shot. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- Segmentation (iAUROC / pAUROC / F1-max): 1-shot 98.0 / 96.7 / 69.6; 10-shot 99.8 / 98.6 / 83.8; versus WinCLIP 72.2 / 87.0 / 31.1, PromptAD 97.8 / 97.3 / 62.7, AnomalyGPT 86.4 / 96.5 / 65.2, DRA 98.5 / 98.2 / 82.3 at 10-shot. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- Failure mode: particle defects are often confused with infilm defects. Removing expert-knowledge prompts costs only small amounts (F1-max 83.8 to 82.1); the transformation layer matters much more. No code release mentioned. — [arXiv HTML](https://arxiv.org/html/2502.14884)

**B2. SEM-CLIP 2.0: Precise Zero-/Few-Shot Learning for Nanoscale Defect Detection in SEM Image** [ABSTRACT ONLY / metadata]
- Qian Jin, Ruidong Li, Yuqi Jiang, Yumeng Liu, Xudong Lu, Yining Chen, Dawei Gao, Qi Sun, Cheng Zhuo. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, DOI 10.1109/TCAD.2026.3663889 (Crossref lists a Nov 2026 issue date; a search snippet of the IEEE page says Early Access 11 Feb 2026). — [IEEE Xplore](https://ieeexplore.ieee.org/document/11393463/), metadata via [Crossref](https://api.crossref.org/works/10.1109/tcad.2026.3663889)
- A search snippet of the IEEE page says it adds discriminative feature learning for open-set classification to detect unknown defect categories. The IEEE page returned empty content to my fetcher; I could not read the abstract or any numbers. Treat details as unverified. — [IEEE Xplore](https://ieeexplore.ieee.org/document/11393463/)

**B3. FabGPT: An Efficient Large Multimodal Model for Complex Wafer Defect Knowledge Queries** [OPENED]
- Yuqi Jiang, Xudong Lu, Qian Jin, Qi Sun, Hanming Wu, Cheng Zhuo (Zhejiang University). ICCAD 2024; arXiv:2407.10810. — [arXiv HTML](https://arxiv.org/html/2407.10810v2)
- Model: built on PandaGPT (Vicuna-7B + frozen ImageBind-Huge) with added prediction module, adapters, detection head and a Q-Former-style modulation module; fully supervised fine-tuning. — [arXiv HTML](https://arxiv.org/html/2407.10810v2)
- Data: proprietary "SEM-WaD": 2,408 SEM images at 480x480 (1,226 defect-free, 1,182 defective), four defect types (hole, particle, pattern deformity, scratch), 7:3 split. — [arXiv HTML](https://arxiv.org/html/2407.10810v2)
- Detection: Image-AUC 91.81 / Pixel-AUC 95.61 / AP 85.80 vs AnomalyGPT 89.96 / 92.58 / 77.64 and LISA 87.67 / 87.26 / 64.20 (baselines re-tuned by the authors). — [arXiv HTML](https://arxiv.org/html/2407.10810v2)
- Q&A accuracy: FabGPT 96.86%, GPT-4 82.57%, LISA 70.00%, AnomalyGPT 69.08%. On unrelated IC knowledge questions (modality-bias test) AnomalyGPT scores 12% and LISA 20% vs 98% for FabGPT and GPT-4. Q&A set is tiny (15 questions per defect type + 50 unrelated; the conclusion says 100) and scoring is thinly described. No code. — [arXiv HTML](https://arxiv.org/html/2407.10810v2)

**B4. LDU-Bench: Multimodal LLM Evaluation for Lithography Defect Understanding under Layout-Varying Circuit Backgrounds** [OPENED]
- Huanglong Ji, Botong Zhao, Shujing Lv, Yue Lv. arXiv:2608.03078, 4 Aug 2026. Affiliations not shown in the HTML I read. — [arXiv abs](https://arxiv.org/abs/2608.03078), [arXiv HTML](https://arxiv.org/html/2608.03078)
- Benchmark from real IC-SEM lithography review images (BEOL, DEP, DPR stages), "normal" + 11 defect categories. Task A triage (1,761 images), Task B morphology recognition (1,761), Task C coarse localization (984 mask-annotated), Task D image-conditioned cause analysis (532 expert-reviewed). — [arXiv HTML](https://arxiv.org/html/2608.03078)
- All models evaluated zero-shot (prompt only). Results, A macro-F1 / B macro-F1 / C DICU / D rubric score: GPT-5.4 0.932 / 0.201 / 0.492 / 0.409; GLM-5V-Turbo 0.884 / 0.408 / 0.353 / 0.297; MiniMax-M3 0.909 / 0.239 / 0.338 / 0.395; Qwen3.6-Plus 0.856 / 0.249 / 0.269 / 0.376; Claude Opus 4.6 0.876 / 0.266 / 0.254 / 0.255; Gemma 4 31B-it (4-bit) 0.504 / 0.060 / 0.046 / 0.080; AnomalyGPT 0.759 (A) and 0.384 (C) only. — [arXiv HTML](https://arxiv.org/html/2608.03078)
- Definition-guided prompting diagnostic: GPT-5.4 morphology accuracy rises from 0.530 (label-only prompt) to 0.630 (definitions supplied), macro-F1 0.480 to 0.604. — [arXiv HTML](https://arxiv.org/html/2608.03078)
- No fine-tuning or few-shot experiments. No code/data URL given in the text I read. — [arXiv HTML](https://arxiv.org/html/2608.03078)

**B5. Failure-Aware Refinement of Vision-Language Model for Lithography Defect Detection** [OPENED]
- Pangyun Jeong, Jiyeong Kong, Yuehua Hu, Dohee Jeong, Kyung-Tae Kang (Hanyang University / Korea University / KITECH, Korea). arXiv:2606.08908, 8 Jun 2026, 6 pages. — [arXiv abs](https://arxiv.org/abs/2606.08908), [arXiv HTML](https://arxiv.org/html/2606.08908)
- Model: Qwen3-VL + LoRA outputs defect counts, classes (bridge, burr, pinch, contamination) and normalized bounding boxes; a second-stage refinement module trained on stage-1 failures and corrected labels revises the output. — [arXiv HTML](https://arxiv.org/html/2606.08908)
- Numbers (AP@0.5 on a simple-pattern lithography test set of unstated size): single-stage mAP 0.554 (bridge 0.805, burr 0.740, pinch 0.670, contamination 0.000); with refinement mAP 0.597 (0.843 / 0.799 / 0.661 / 0.083). No YOLO or other detector baseline; no zero-shot result; ICCAD-2013-derived measured images tested qualitatively only. No code. — [arXiv HTML](https://arxiv.org/html/2606.08908)

**B6. GenAI applications of vision-language models for semiconductor defect classification** [ABSTRACT ONLY]
- Ting-Hung (Tim) Lin, Hung-Jen Chen, Yuan-Chung Wei, Sung-Po Yang, Yung-Lun Lin, Parthasarathy Sriram, Guan-Hong Liou, Yu-Chieh Huang, Yi-Hsuan Chiu, Po-Chun Lai, Yiyi Wang, Mark Peng. Proc. SPIE 13426, Metrology, Inspection, and Process Control XXXIX (SPIE Advanced Lithography + Patterning 2025), paper 134260G, published Apr 2025, DOI 10.1117/12.3064772. — [SPIE Digital Library](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13426/3064772/GenAI-applications-of-vision-language-models-for-semiconductor-defect-classification/10.1117/12.3064772.short); abstract text retrieved via [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3064772?fields=title,abstract,authors,year,venue)
- Abstract claims: "industry-first case study" integrating VLMs for semiconductor image detection and classification; fine-tunes a VLM so classification needs fewer training samples (few-shot framing) because CNN models need thousands of images and retraining for each new product/process/defect type; also uses a self-supervised ViT "Vision Foundation Model"; mentions large fabs producing over 1,000 TEM samples per day. Affiliations are not in the metadata I retrieved (several author names match the NVIDIA blog byline above). Abstract was truncated; no numbers seen; SPIE page itself returned empty to my fetcher. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3064772?fields=title,abstract,authors,year,venue)

**B7. Die-to-prompt: visual language model-based defect inspection and anomaly detection** [ABSTRACT ONLY]
- Single author, listed as "Yu Ding" by Crossref and "Yuan Ding" by Semantic Scholar (conflict; affiliation not retrieved). Proc. SPIE 13426 (2025), paper 134262C, DOI 10.1117/12.3052174. — [SPIE Digital Library](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13426/134262C/Die-to-prompt--visual-language-model-based-defect-inspection/10.1117/12.3052174.full); abstract via [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3052174?fields=title,abstract,authors,year,venue)
- Abstract claims zero-shot defect inspection of patterned wafers/reticles with no reference image and no model training, using the NVIDIA "Cosmos Nemotron" VLM with just a prompt and target image, as an alternative to die-to-die / die-to-database; no numbers in the abstract. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3052174?fields=title,abstract,authors,year,venue)

#### C. Closely related packaging / PCB / AOI

**C1. Progressive Alignment with VLM-LLM Feature to Augment Defect Classification for the ASE Dataset** [OPENED]
- Chih-Chung Hsu, Chia-Ming Lee, Chun-Hung Sun, Kuang-Ming Wu (National Cheng Kung University; ASE Group Corporate R&D, Taiwan). arXiv:2404.05183, Apr 2024, MULA 2024 workshop. — [arXiv abs](https://arxiv.org/abs/2404.05183), [arXiv HTML](https://arxiv.org/html/2404.05183v1)
- VLM/LLM used as feature extractors (InstructBLIP + LLaMA2-7B prompted to produce extra-modality text features, plus OCR of numbers burned into the image), fused with ResNet50 image features. Data: ASE AOI images of drilled holes, 455 samples (325 train / 130 test), five classes; public status not stated. — [arXiv HTML](https://arxiv.org/html/2404.05183v1)
- Multi-class macro-F1: proposed 75.91 (80.77 with augmentation) vs EfficientNet-b6 64.58, CrossViT-18 51.33, DeiT-B 39.96. Limitation: needs paired text/numeric records alongside images. No code. — [arXiv HTML](https://arxiv.org/html/2404.05183v1)

**C2. UniPCB: A Unified Vision-Language Benchmark for Open-Ended PCB Quality Inspection** [OPENED]
- Fuxiang Sun, Xi Jiang, Jiansheng Wu, Haigang Zhang, Feng Zheng, Jinfeng Yang (Shenzhen Polytechnic University; SUSTech; USTL). arXiv:2601.19222, 27 Jan 2026. — [arXiv abs](https://arxiv.org/abs/2601.19222), [arXiv HTML](https://arxiv.org/html/2601.19222)
- 6,581 PCB images, 23,359 bilingual QA pairs, 14 subtasks. Average scores: PCB-GPT (Qwen2.5-VL-7B + LoRA, 3-stage curriculum ending in GRPO RL) 67.3; GPT-5 66.5; Gemini 2.5 Pro 64.9; Qwen3-VL-Instruct 58.6; LLaVA-OV 58.1; base Qwen2.5-VL 55.0; AnomalyGPT 37.4. PCB-GPT more than doubles the best competitor on fine-grained localization. Release promised, no URL in text. — [arXiv HTML](https://arxiv.org/html/2601.19222)

#### D. Summary table of zero-shot vs few-shot vs fine-tuned numbers on wafer maps (all from sources above)
- CLIP ViT-B/32 zero-shot, 9 classes, 140 val maps: 20.7% — [SemiFA](https://arxiv.org/html/2604.13236)
- CLIP zero-shot, MixedWM38 9 single-label classes, 900 test maps: 30.33%; LLaVA 12.90%; Phi-3.5 11.11%; GPT-4o zero-shot 20.70% — [DefectGPT](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Cosmos-Reason1-7B zero-shot, WM-811K 8 classes, 160 test maps: 14.37% — [Cosmos Cookbook](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html)
- GPT-4o zero-shot on raw image, 6 merged classes: 37.5% (Mixed-WM38), 43.7% (WM811K); class names only: 63.6% — [Cao & Tao](https://arxiv.org/html/2610.35080)
- GPT-4o few-shot in-context (5 per class available): 48.78%; with generated descriptions + self-reflection (DefectGPT, 2-shot): 67.11% — [DefectGPT](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- GPT-4o zero-shot with connected-component highlighting + ordered class rules, 6 classes: 93.8% (Mixed-WM38), 81.3% (WM811K) — [Cao & Tao](https://arxiv.org/html/2610.35080)
- Fine-tuned VLM: PaliGemma QLoRA F1 94.42% on WM811K (8 classes, about 15K training maps) — [STMicro CEUR](https://ceur-ws.org/Vol-3923/Paper_2.pdf); Cosmos-Reason1 SFT 96.8% with 800 training images — [Cosmos Cookbook](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html)

### Inferences
- The numbers above are not directly comparable (6 vs 8 vs 9 classes, different subsets, test sets from 140 to 9,000 maps, accuracy vs F1), but the ordering is consistent across four independent sources: raw zero-shot VLM on wafer maps is near chance; in-context examples roughly double it; textual class definitions plus image preprocessing give the largest training-free gain; fine-tuning closes the gap to CNNs.
- The single strongest training-free lever reported is not the text prompt alone but making the pattern visually salient (connected-component highlighting took GPT-4o from 37.5% to 93.3% before multi-region prompting added 0.5 point). This suggests perception, not reasoning, is the bottleneck for wafer maps.
- For real SEM review images, there is no public benchmark with class labels that VLM papers share; every SEM result (SEM-CLIP, FabGPT, LDU-Bench, IBM) is on a private dataset, so cross-paper accuracy comparison is not possible.
- Much of the 2026 work is single-author or small-group preprints (SemiFA, WaferSAGE, Cao & Tao, Qwen3-VL lithography) with small test sets (31-160 images in three of them); results should be treated as indicative.

### Gaps
- I found no paper reporting GPT-4V / GPT-4o / Gemini / Claude zero-shot or few-shot multi-class accuracy on real SEM review images with a standard ADC class list, other than LDU-Bench's morphology task (macro-F1 only, private data).
- I found no VLM/MLLM paper in IEEE Transactions on Semiconductor Manufacturing or ASMC proceedings. The closest ASMC 2025 paper (IBM, DINOv2) is vision-only. IEEE Xplore pages did not render for my fetcher, so absence is not proven.
- No VLM paper was found evaluating the full 38-class mixed-type MixedWM38 task (all use single-defect subsets).
- WamGLM numeric results, SEM-CLIP 2.0 results, and full text of both SPIE 13426 papers could not be read (paywall / bot blocking).
- [UNVERIFIED LEAD] A search snippet of Cao & Tao's reference list mentions an "efficient zero-shot wafer classification method based on the large multi-modal model" in IEEE TCAD Early Access 2026; I could not identify or open it.
- [UNVERIFIED LEAD] A search snippet claimed NVIDIA's OmniVinci paper (arXiv:2510.15870) reports WM-811K fine-tuning results beating VILA/NVILA; the abstract page I opened does not mention wafers, and I did not read the full text. — [arXiv abs](https://arxiv.org/abs/2510.15870)
- Excluded as not confirmed semiconductor: Megahed & Chen "Beyond CLIP" (arXiv:2610.41199; "five manufacturing case studies", domain unstated in the abstract; 2-shot accuracy 0.67-0.84 for CLIP vs 0.75-1.00 for newer models) — [arXiv abs](https://arxiv.org/abs/2610.41199); Baeuerle et al. "Are Foundation Models Ready for Industrial Defect Recognition?" (arXiv:2509.20479; says all tested foundation models fail on custom real-world data, domain unstated) — [arXiv abs](https://arxiv.org/abs/2509.20479); ETASR "VLM-AOI" paper (dataset unnamed, possibly PCB, no numbers in abstract) — [ETASR page](https://etasr.com/index.php/ETASR/article/view/18859).

---

## Key Question 2: Has anyone built an "agent" or pipeline that ingests defect definitions/specs/documents and labels images accordingly? Any LLM-agent work for defect review / ADC?

### Takeaway
I found no published paper in which an agent reads a fab's defect-definition document or classification spec and then labels SEM/optical defect images accordingly; the closest academic items inject hand-written or LLM-generated class definitions into the prompt (Cao & Tao; DefectGPT; LDU-Bench's definition-guided diagnostic), and the "agent" papers (SemiFA, Samsung's Defect Agent blog) target downstream root-cause analysis and reporting with a conventional classifier doing the labeling.

### Cited Findings
- Definition-as-prompt, hand-written: Cao & Tao encode each wafer-map class as a structured rule (morphology + spatial anchor + exclusion condition) and show that class-names-only prompting gets 63.6% vs 93.8% with rules and highlighting; the order in which definitions are presented shifts overall accuracy by up to 3.7 points (90.1-93.8%). — [arXiv HTML](https://arxiv.org/html/2610.35080)
- Definition-as-prompt, model-generated and self-refined: DefectGPT has GPT-4o write its own per-class defect descriptions, then refines them through a predict / feedback / self-reflection loop on 1-5 labeled examples per class ("hypothesis-first learning"). Initial generated descriptions alone help less than refined ones; with refined descriptions GPT-4o few-shot reaches 78.00% Top-1 on one ablation setting. This is the closest published analogue to "an engineer learning the definitions", but definitions come from the model, not from a spec document. — [BMVC paper PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Definition-guided prompting on real SEM lithography images gives a modest gain: GPT-5.4 morphology accuracy 0.530 to 0.630 (macro-F1 0.480 to 0.604) when class definitions are supplied instead of labels only. The authors note that label semantics differ across fabs and that blind human labeling disagrees on visually adjacent categories. — [arXiv HTML](https://arxiv.org/html/2608.03078)
- SEM-CLIP uses expert-knowledge text prompts (template-level and state-level) as priors for CLIP; ablating the detailed prompts changes segmentation F1-max only from 83.8 to 82.1. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- YOLO-LA found that longer, detailed textual class descriptions did not beat short base prompts as text prototypes (base prompts best at 84.44%). — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/)
- SemiFA (agentic): LangGraph pipeline of four LLaVA-1.6 agents (DefectDescriber, RootCauseAnalyzer, SeverityClassifier, RecipeAdvisor) + report generator, with Qdrant retrieval of historical cases and SECS/GEM equipment telemetry. Labeling is done by DINOv2+MLP, not the agent. Median 48.4 s per report on an A100. Ablation on only 5 cases with a GPT-4o judge: full system 3.60 vs description-only 2.74; removing retrieval scored higher (3.73) than the full system. Telemetry and retrieval used manually authored representative logs, not live fab infrastructure. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Samsung "Defect Agent" [VENDOR, NOT PEER-REVIEWED]: Samsung Semiconductor tech blog (date not stated; an image path suggests Nov 2026) describing a multimodal system with three layers (Vision AI for defect images, Multimodal AI linking manufacturing data, Multimodal Reasoning for root cause) and six task agents (Phenomenon Analysis, Anomaly Detection, Suspect Analysis, Root Cause Determination, Countermeasure Establishment, Action Control) in an observation / hypothesis / additional-analysis / re-evaluation loop. No model names, no accuracy, no dataset, no linked paper; only the claim that analysis taking "hours" now takes "minutes". — [Samsung tech blog](https://semiconductor.samsung.com/news-events/tech-blog/defect-agent-advancing-semiconductor-defect-control-through-ai/)
- NVIDIA positions VLMs for auto-labeling of wafer maps and pairs them with the Video Search and Summarization agent blueprint; it claims auto-labeling cuts model build time "up to 2x" with no study details. — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/)
- Retrieval-augmented wafer reasoning: "Wafer defect semantic reasoning via a three-stage retrieval-augmented system in semiconductor manufacturing", Xinting Liao, Jie Zhang, Youlong Lyu, Junliang Wang, Journal of Manufacturing Systems 85:269-286 (2026), DOI 10.1016/j.jmsy.2025.12.026. [metadata only; abstract unavailable, so whether it uses a VLM on images is unverified]. — [Crossref record](https://api.crossref.org/works/10.1016/j.jmsy.2025.12.026)

### Inferences
- A spec-ingesting labeling agent (documents with definitions and reference images in, labels out, with a feedback loop) appears to be an open niche in the published semiconductor literature as of Dec 2026. The building blocks have each been shown in isolation: textual definitions help (Cao & Tao, LDU-Bench), self-refined definitions from a few labeled examples help more (DefectGPT), and retrieval of historical cases is used for root cause (SemiFA) but not for labeling.
- Evidence on definitions is mixed in magnitude: large on wafer maps when combined with visual highlighting, only +10 points accuracy on real SEM morphology (LDU-Bench), and negligible for CLIP-style text prototypes (SEM-CLIP ablation, YOLO-LA). Text definitions alone seem insufficient for fine-grained SEM classes; reference images or adaptation are likely needed.
- Prompt-order sensitivity (Cao & Tao) and inconsistent shot scaling beyond 2 shots (DefectGPT) imply that an agent that simply dumps a long spec into context may behave unstably; ordering and selection of definitions and exemplars are first-order design variables.

### Gaps
- No paper found on VLM/LLM agents performing ADC on review-SEM images with human-in-the-loop correction, active learning over definitions, or automatic conversion of a classification spec (PDF/PowerPoint with example images) into a labeling policy.
- [UNVERIFIED LEADS, not semiconductor, not opened] Two GitHub projects surfaced in search that ground VLM inspection in specification documents via RAG: github.com/siamin20/grounded-visual-inspector and github.com/wuqikui/defect-inspection-agent. I did not open them and they are not papers.
- Samsung's blog gives no technical detail; no Samsung, SK hynix, TSMC, Intel, KLA, Applied Materials or ASML peer-reviewed paper on an LLM defect agent was found.

---

## Key Question 3: Are there domain-specific VLMs or foundation models for semiconductors (fine-tuned LLaVA for SEM, foundation models from Samsung, SK hynix, TSMC, Intel, imec, KLA, Applied Materials, ASML)?

### Takeaway
Domain-specific MLLMs exist only as academic or vendor prototypes on small datasets: FabGPT (PandaGPT/Vicuna-7B on 2.4K proprietary SEM images), WamGLM and WaferSAGE (wafer-map VQA), PCB-GPT (PCB), plus NVIDIA's Cosmos Reason / NV-DINOv2 recipes; I found no published SEM-pretrained vision-language foundation model from any major fab or equipment vendor.

### Cited Findings
- FabGPT (Zhejiang Univ., ICCAD 2024): PandaGPT-based MLLM fine-tuned on 2,408 in-house SEM images; detection + Q&A; not released. — [arXiv HTML](https://arxiv.org/html/2407.10810v2)
- SEM-CLIP and SEM-CLIP 2.0 (Zhejiang Univ., ICCAD 2024 and IEEE TCAD 2026): CLIP adapted to SEM defects with few-shot data; proprietary 1,332-image dataset; no code. — [arXiv HTML](https://arxiv.org/html/2502.14884), [Crossref record for 2.0](https://api.crossref.org/works/10.1109/tcad.2026.3663889)
- WamGLM (Xi'an Jiaotong Univ., Applied Soft Computing, Dec 2025): wafer-map MLLM with the WaferMapVMQA multi-turn dialogue dataset; abstract says code is on GitHub. — [XJTU repository page](https://scholar.xjtu.edu.cn/zh/publications/wamglm-a-multimodal-large-scale-language-model-for-wafer-map-defe/)
- WaferSAGE (ECUST / Huahong Grace, Apr 2026): Qwen3-VL-4B with LoRA SFT + RL on about 29K synthetic wafer-map VQA examples; motivation is on-premise deployment; dataset public. — [arXiv HTML](https://arxiv.org/html/2604.27629v1)
- Qwen3-VL + LoRA for lithography defect detection with bounding boxes (Hanyang / KITECH, Jun 2026). — [arXiv HTML](https://arxiv.org/html/2606.08908)
- PaliGemma-3b QLoRA on wafer maps by STMicroelectronics (the only fab-authored VLM paper I could fully read). — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- PCB-GPT (Qwen2.5-VL-7B, LoRA, three-stage curriculum with GRPO) with the UniPCB benchmark. — [arXiv HTML](https://arxiv.org/html/2601.19222)
- NVIDIA [VENDOR]: Cosmos Reason 1 (7B VLM) fine-tuning recipe for wafer maps; NV-DINOv2 vision foundation model with self-supervised domain adaptation on unlabeled fab images: "up to 8.9%" higher accuracy at one unnamed manufacturer, and PCB accuracy 93.84% to 98.51% after domain adaptation on about 1M unlabeled images with about 600 labeled training images. The blog states general foundation models lack the detail needed for e-beam and optical-microscopy images without domain adaptation. — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/)
- SPIE 2025 paper by Lin et al. describes fine-tuning a VLM for semiconductor images plus a self-supervised ViT "Vision Foundation Model", calling it an industry-first case study. — [Semantic Scholar API abstract](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3064772?fields=title,abstract,authors,year,venue)
- Vision-only foundation-model reference point from a fab: IBM (Huang, Sieg, Karlinsky, Flores, Sheraw, Zhang; ASMC 2025; arXiv:2506.03345) used DINOv2 transfer and semi-supervised learning on IBM Albany 300 mm data, 11 defect types, more than 7,400 SEM images, reporting over 90% accuracy with fewer than 15 images per class. — [arXiv abs](https://arxiv.org/abs/2506.03345)
- SemiFA tried QLoRA fine-tuning of LLaVA-1.6 on 790 image-text pairs and reports severe overfitting (loss near zero within the first epoch, degraded held-out outputs), so it ships the base model un-tuned. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Samsung's Defect Agent blog names "Vision AI" and "Multimodal Reasoning" layers but no model. — [Samsung tech blog](https://semiconductor.samsung.com/news-events/tech-blog/defect-agent-advancing-semiconductor-defect-control-through-ai/)

### Inferences
- Fine-tuning recipes cluster around small open VLMs (3-8B: PaliGemma-3b, Qwen3-VL-4B/8B, Qwen2.5-VL-7B, Cosmos-Reason1-7B, Vicuna-7B) with LoRA/QLoRA, driven by on-premise data-confidentiality constraints that several papers state explicitly.
- For SEM/e-beam images, the practical state of the art in fab-authored work (IBM, NVIDIA) is a self-supervised vision encoder (DINOv2 family) with a light head, with the VLM used for wafer maps, explanation and Q&A rather than for die-level classification.

### Gaps
- No verifiable published foundation model or VLM paper found from Samsung, SK hynix, TSMC, Intel, imec, KLA, Applied Materials or ASML. Affiliations of the SPIE 13426 authors (B6, B7) were not retrievable; several B6 names overlap with NVIDIA's blog byline.
- No public SEM defect image-text dataset was found; FabGPT's SEM-WaD, SEM-CLIP's dataset and LDU-Bench data are not (visibly) released.
- I did not find the WamGLM GitHub URL or verify its license/contents.

---

## Key Question 4: What do these papers say fails (domain gap, fine-grained confusion, hallucinated explanations, resolution)?

### Takeaway
The consistently reported failures are (1) domain gap that leaves off-the-shelf VLMs near chance, (2) binary triage working while fine-grained type naming and localization do not, (3) confusion between visually adjacent classes, and (4) fluent but weakly grounded root-cause text; hallucination is rarely measured directly, and input resolution was found not to matter for wafer maps.

### Cited Findings
- Domain gap / near-chance zero-shot: CLIP 20.7% on 9 classes (chance 11.1%); Cosmos-Reason1 14.37% on 8 classes; LLaVA 12.90% and Phi-3.5 11.11% on 9 classes; GPT-4o 20.70% zero-shot. — [SemiFA](https://arxiv.org/html/2604.13236), [Cosmos Cookbook](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html), [DefectGPT](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Triage does not transfer to fine-grained review: on real IC-SEM lithography images GPT-5.4 gets 0.932 macro-F1 for defect / no-defect but 0.201 for morphology recognition; best morphology score of any model is 0.408 (GLM-5V-Turbo); best localization DICU 0.492; authors identify morphology alignment, effective localization and evidence-to-cause mapping as the bottlenecks. — [LDU-Bench](https://arxiv.org/html/2608.03078)
- Grounded-sounding but wrong causes: in LDU-Bench explanations cite visible cues (mean evidence-faithfulness about 0.755, measured hallucination rate 1.2%), yet the best cause-analysis score on that subset is only 0.216, i.e. low hallucination of visual evidence does not imply correct diagnosis. — [LDU-Bench](https://arxiv.org/html/2608.03078)
- Localization failure pattern: oversized boxes reach high ground-truth coverage but low DICU. — [LDU-Bench](https://arxiv.org/html/2608.03078)
- Open-weight local model collapse: Gemma 4 31B-it (4-bit) scores 0.504 / 0.060 / 0.046 / 0.080 across the four LDU-Bench tasks and has the lowest output-format validity (99.34%). — [LDU-Bench](https://arxiv.org/html/2608.03078)
- Fine-grained confusions: particle vs infilm on SEM — [SEM-CLIP](https://arxiv.org/html/2502.14884); Near-full vs Random, Edge-Ring vs Edge-Loc, Donut and Scratch hard — [STMicro CEUR](https://ceur-ws.org/Vol-3923/Paper_2.pdf); Donut vs Local/Center and Edge vs Scratch/Local, Random weakest — [Cao & Tao](https://arxiv.org/html/2610.35080); scratch recall 0.722 and no_defect precision 0.643 (defective wafers called clean, flagged as the most safety-critical error) — [SemiFA](https://arxiv.org/html/2604.13236).
- Rare-class collapse after fine-tuning: contamination AP 0.000 after LoRA fine-tuning of Qwen3-VL, only 0.083 after refinement; direct fine-tuning yields false positives, missed defects and wrong defect types. — [Qwen3-VL lithography](https://arxiv.org/html/2606.08908)
- Error taxonomy for a fine-tuned wafer-map VLM: over-specificity 23%, missed subtle patterns 19%, incorrect root cause 15%, hallucinated position 12%. — [WaferSAGE](https://arxiv.org/html/2604.27629v1)
- Prompt fragility: order of class rules changes accuracy by up to 3.7 points and shifts errors between classes; single-query variance not characterized. — [Cao & Tao](https://arxiv.org/html/2610.35080)
- More examples are not monotonic: beyond 2 shots, in-context gains are inconsistent and sometimes negative. — [DefectGPT](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf)
- Resolution: for wafer maps, PaliGemma at 224 / 448 / 896 px gives the same F1 (94.21 / 94.15 / 94.17) while training time rises from about 25 h to about 120 h — [STMicro CEUR](https://ceur-ws.org/Vol-3923/Paper_2.pdf); YOLO-LA attributes errors to very low effective map resolution (about 26x26) — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/); real-data WM811K is 12.5 points harder than Mixed-WM38 because of variable map sizes and fragmented patterns — [Cao & Tao](https://arxiv.org/html/2610.35080).
- Small-data fine-tuning overfits: QLoRA on 790 pairs collapsed; base LLaVA uses generic rather than precise domain terminology. — [SemiFA](https://arxiv.org/html/2604.13236)
- Modality bias after domain fine-tuning: AnomalyGPT and LISA tuned on SEM data answer only 12% and 20% of unrelated IC knowledge questions correctly. — [FabGPT](https://arxiv.org/html/2407.10810v2)
- PCB (adjacent domain): general MLLMs show hallucinations, inaccurate localization, and lack the domain knowledge to tell normal circuit design from true defects; AnomalyGPT is biased toward "no defect" (high accuracy, low recall) while other models over-predict defects in one-shot. — [UniPCB](https://arxiv.org/html/2601.19222)
- Cost / latency: 0.5-1 s per image via API — [Cao & Tao](https://arxiv.org/html/2610.35080); 48.4 s per agentic report on an A100 — [SemiFA](https://arxiv.org/html/2604.13236); hours-to-days of VLM fine-tuning vs minutes for CNNs — [STMicro CEUR](https://ceur-ws.org/Vol-3923/Paper_2.pdf).
- Evaluation weakness is itself a reported limitation: LLM-as-judge scoring on tiny sets (31 maps in WaferSAGE; 5 cases in SemiFA's ablation), LLM-generated reference narratives reviewed by one author. — [WaferSAGE](https://arxiv.org/html/2604.27629v1), [SemiFA](https://arxiv.org/html/2604.13236)

### Inferences
- The failure profile is perception-limited, not language-limited: models describe what they see faithfully (LDU-Bench 1.2% hallucination) but mis-see or mis-name fine-grained morphology; hence definition text helps only modestly while visual preprocessing or encoder adaptation helps a lot.
- "Defect vs no defect" numbers from VLM demos (about 0.86-0.93 F1 zero-shot on SEM in LDU-Bench) should not be extrapolated to multi-class ADC performance.
- Fab-specific label semantics (LDU-Bench) mean a model cannot know a site's class boundaries from pretraining; some site-specific grounding (definitions plus exemplars) is structurally required.

### Gaps
- No paper quantified hallucinated explanations for SEM defect classification against expert ground truth beyond LDU-Bench's evidence-faithfulness score; SemiFA explicitly does not measure hallucination.
- No study isolates the effect of SEM image resolution, field of view, or multi-perspective/detector channels (e.g. SE vs BSE, reference vs defect image pairs) on VLM accuracy.
- No reported calibration / confidence-reliability analysis for VLMs on semiconductor defects in the papers opened.

---

## Key Question 5: How do VLM approaches compare against classical CNN/ViT ADC baselines in these papers?

### Takeaway
Where a comparison exists, fine-tuned or adapted VLMs match or modestly beat CNN/ViT baselines (plus 2-3 points F1 with full data; larger margins in few-shot or tiny-data settings), while un-tuned VLMs lose badly to even small supervised models; a frozen self-supervised vision encoder with a small head is a very strong, cheap baseline that several papers use instead of the VLM for the actual classification.

### Cited Findings
- Full-data wafer maps (STMicro): PaliGemma QLoRA 94.42 F1 vs VGG16 91.85, ResNet 91.53, XGBoost 91.91 on WM811K (authors: +2.5% over DL); on WMPR 99.46 vs 99.05 (ResNet) and 99.28 (XGBoost), i.e. +0.2%. Cost: 25-120 h vs 22-41 min of training. Authors frame the trade-off as business-dependent. — [CEUR-WS PDF](https://ceur-ws.org/Vol-3923/Paper_2.pdf)
- Few-shot SEM (Zhejiang): at 10-shot, SEM-CLIP 83.7% accuracy vs ViT 81.2%, ResNet50+ViT 81.2%, EfficientNet 78.5%, ResNet101 71.4% (ImageNet-21K-pretrained baselines); +2.5 points accuracy and +2.8 F1 over the best baseline. — [arXiv HTML](https://arxiv.org/html/2502.14884)
- Small-data wafer maps (SemiFA, 790 train): frozen DINOv2 + MLP 92.1% vs fine-tuned ResNet-50 82.9% vs zero-shot CLIP 20.7%. — [arXiv HTML](https://arxiv.org/html/2604.13236)
- Tiny packaging-AOI dataset (ASE, 325 train): VLM/LLM-feature-augmented model 75.91-80.77 macro-F1 vs EfficientNet-b6 64.58, CrossViT-18 51.33, DeiT-B 39.96. — [arXiv HTML](https://arxiv.org/html/2404.05183v1)
- Text-prototype alignment adds only +0.39 to +2.25 points over the same YOLO backbone as a plain classifier on WM-811K. — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12844300/)
- Versus anomaly-detection specialists on SEM: SEM-CLIP 10-shot iAUROC 99.8 vs DRA 98.5, PromptAD 97.8, AnomalyGPT 86.4, WinCLIP 72.2 — [arXiv HTML](https://arxiv.org/html/2502.14884); FabGPT Image-AUC 91.81 vs AnomalyGPT 89.96, PRN 78.12 — [arXiv HTML](https://arxiv.org/html/2407.10810v2); on LDU-Bench triage, AnomalyGPT (0.759) is below every commercial MLLM except none (commercial range 0.856-0.932) but its localization (0.384) beats all MLLMs except GPT-5.4 (0.492) — [arXiv HTML](https://arxiv.org/html/2608.03078).
- Papers with NO supervised CNN/ViT baseline: Cao & Tao (GPT-4o zero-shot, 81.3-93.8%), DefectGPT (67.11%), LDU-Bench, Qwen3-VL lithography (no detector baseline at all), WaferSAGE. — [Cao & Tao](https://arxiv.org/html/2610.35080), [DefectGPT](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_502/paper.pdf), [LDU-Bench](https://arxiv.org/html/2608.03078), [Qwen3-VL lithography](https://arxiv.org/html/2606.08908), [WaferSAGE](https://arxiv.org/html/2604.27629v1)
- Vision-only few-label reference on real SEM: IBM reports over 90% accuracy on 11 SEM defect types with fewer than 15 labeled images per class using DINOv2. — [arXiv abs](https://arxiv.org/abs/2506.03345)
- Vendor framing of why VLMs anyway: CNN-based ADC needs thousands of images and retraining for each new product/process/defect type; VLMs add explanation, Q&A, auto-labeling and multimodal context. — [SPIE abstract via Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1117/12.3064772?fields=title,abstract,authors,year,venue), [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-semiconductor-defect-classification-with-generative-ai-and-vision-foundation-models/)

### Inferences
- No paper shows a prompted (un-tuned) general MLLM matching a supervised CNN/ViT on a like-for-like semiconductor test set. The best training-free result (Cao & Tao, 81.3% on a 6-class WM811K subset) sits below the 91-94 F1 that supervised models reach on the harder 8-class version, and the paper did not run that comparison.
- The honest baseline for any new VLM labeling system is not ResNet-from-scratch but frozen DINOv2 (or similar) + linear/MLP head trained on 10-15 images per class: it reaches about 90%+ in both IBM's SEM study and SemiFA's wafer-map study, at negligible cost.
- The measurable VLM advantage in these papers is in the low-label regime and in non-classification outputs (descriptions, Q&A, root-cause text), not in peak closed-set accuracy.

### Gaps
- No head-to-head of prompted frontier MLLMs (with definitions + exemplars) vs DINOv2-few-shot vs production ADC on the same real SEM review dataset was found.
- No paper reports VLM-vs-CNN comparison on throughput/cost at fab volumes beyond the per-image latency figures above.
- Per-class numbers for the Cosmos Reason fine-tune are only in images on the recipe page and could not be extracted.
