# Datasets and open-source code for a VLM-based semiconductor / industrial defect-labeling PoC

Verification note (applies to the whole file): every item below was opened on 2026-12-10 via its page, its raw README/dataset card, or the host's public metadata API (Hugging Face API, GitHub API, Kaggle API, Zenodo API). Star counts, download counts and "last pushed" dates are as of that day. Anything I could not confirm from the opened page is marked **UNVERIFIED** or listed under Gaps. Kaggle HTML pages render only a title to automated fetches, so Kaggle facts come from Kaggle's metadata API (title, license, size, description).

## Q1. Which open datasets contain REAL semiconductor defect images?

### Takeaway
Public real semiconductor data is dominated by wafer bin maps (WM-811K, MixedWM38); the only openly downloadable, commercially usable real SEM defect set I could verify is Infineon/KAI's Carinthia (4,591 SEM images, 6 numeric classes, CC BY 4.0) and its mask-augmented version Carinthia-S. Other SEM/lithography datasets named in 2025-2026 papers (IC-SEM, LDU-Bench, SEM-CLIP data) had no verifiable public download.

### Cited Findings

**Real SEM**
- **Carinthia dataset** — real SEM images of defects on one production layer of unstructured wafers; 4,591 images "unevenly distributed in six defect classes"; license CC BY 4.0; published 2024-02-27 by KAI GmbH / Infineon authors; files `data.zip` (133,840,870 bytes) + `carinthia_dataset.html`. Single-label classification (CSV with `image_path, file_name, label`). No text descriptions. — [Zenodo 10715190](https://zenodo.org/records/10715190)
- Carinthia caveats, from the bundled description file: classes are anonymous integers 1-6 (no semantic defect names); highly imbalanced; class 2 has only 8 images and class 5 only 4; class 6 images show **no defect** (SEM tool mis-alignment images); defects usually centred; some images show a framing square artefact. — [carinthia_dataset.html on Zenodo](https://zenodo.org/records/10715190/files/carinthia_dataset.html?download=1)
- **Carinthia-S** — same 4,591 SEM images, each paired with an expert-validated binary segmentation mask, six classes; CC BY 4.0; published 2025-08-20; `data.zip` 139,225,942 bytes. — [Zenodo 16895427](https://zenodo.org/records/16895427)

**Wafer bin maps (electrical test maps, not photographs)**
- **WM-811K (LSWMD)** — Kaggle title "WM-811K wafer map", license **CC0: Public Domain**, 2,095,505,977 bytes (the `LSWMD.pkl` pickle), last updated 2018-02-26, ~26.8k downloads; reference paper Wu, Jang, Chen, IEEE TSM 2015. — [Kaggle qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (metadata via [Kaggle API](https://www.kaggle.com/api/v1/datasets/view/qingyi/wm811k-wafer-map))
- WM-811K size/classes as described by downstream repos I opened: "811,457 wafer maps, 9 defect classes" ([yz847zzz/WaferDefectClassifier](https://github.com/yz847zzz/WaferDefectClassifier)); the eight defect labels are center, donut, edge-loc, edge-ring, loc, near-full, random, scratch, plus `none` (normal) ([jasonjiang8866/waferVLM](https://github.com/jasonjiang8866/waferVLM)). Single-label. No text.
- WM-811K HF mirror containing `LSWMD.pkl` plus `train.pkl/valid.pkl/test.pkl`; no license tag. — [HF lslattery/wafer-defect-detection](https://huggingface.co/datasets/lslattery/wafer-defect-detection)
- **MixedWM38** — "more than 38000 wafer maps, including 1 normal pattern, 8 single defect patterns, and 29 mixed defect patterns, a total of 38"; 52x52 arrays (0 blank, 1 pass, 2 fail); label is an 8-dim multi-hot vector over the 8 basic defect types, so it is **multi-label**; collected in a wafer fab, **but class-balanced with GAN-generated maps**. Repo has 145 stars, no license file. — [GitHub Junliangwangdhu/WaferMap](https://github.com/Junliangwangdhu/WaferMap)
- MixedWM38 on Kaggle: license field is "Data files © Original Authors" (not an open license), 413 MB, updated 2025-01-08. — [Kaggle co1d7era/mixedtype-wafer-defect-datasets](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)
- MixedWM38 HF mirror: 38,000 samples, states "~19,000 authentic" + "~19,000 GAN-generated"; tagged CC BY 4.0 by the uploader (conflicts with the Kaggle "© Original Authors" field — treat license as unclear). — [HF oliversinn/waferguard-dataset](https://huggingface.co/datasets/oliversinn/waferguard-dataset)
- **WaferVista** (2026) — 30,332 samples, 16 wafer-pattern classes, four 64x64 views per sample (single-bin map, multi-bin map, profile map, defect-density map); derived from WM-811K, and the three extra views are **synthesized**; CC BY 4.0; shipped as a pandas pickle; splits 21,232/4,550/4,550. — [HF JJ01X/WaferVista](https://huggingface.co/datasets/JJ01X/WaferVista)

**PCB (adjacent to semiconductor; optical)**
- **DeepPCB** — 1,500 image pairs (defect-free template + aligned tested image) from a linear-scan CCD; 6 defect types: open, short, mousebite, spur, pin hole, spurious copper; bounding boxes with class id; multiple defects per image; README states some defects were manually added to real images; MIT license; 593 stars; last push 2018. — [GitHub tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)
- **PKU-Market-PCB (a.k.a. HRIPCB)** — Kaggle copy: "1386 images with 6 kinds of defects (missing hole, mouse bite, open circuit, short, spur, spurious copper)", defects "made by photoshop" i.e. **synthetic defects on real boards**; license "Unknown". — [Kaggle akhatova/pcb-defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- PKU-Market-PCB cleaned repack: images come from 10 template boards, 3-5 generated defects of a single class per image; upstream has **no stated license**; upstream train/val split leaks all 10 boards across both halves; board-disjoint split provided (541/152 images). — [HF KeenForgeAI/PKU-Market-PCB-corrected](https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected). Note the count conflict: 1,386 (Kaggle copy) vs 693 (541+152 in this repack); I did not resolve it.
- **VisA** includes 4 PCB subsets (PCB1-PCB4, ~1,000 normal + 100 anomalous each, 4-7 anomaly classes each). — [GitHub amazon-science/spot-diff](https://github.com/amazon-science/spot-diff)

**2025-2026 items referenced in papers but NOT verified as downloadable**
- IC SEM defect dataset with "15 defect types" across "three key fabrication stages" (arXiv 2511.03120); the abstract page gives no data/code link. — [arXiv 2511.03120](https://arxiv.org/abs/2511.03120)
- LDU-Bench (lithography defect understanding for MLLMs: triage, morphology, coarse localization, cause analysis, on real lithography/IC review images); abstract page lists no dataset or code URL, and an HF search for "LDU-Bench" returned nothing. — [arXiv 2608.03078](https://arxiv.org/abs/2608.03078)
- A third-party catalogue (checked 2026-11-17 by its author) lists a "Long-tailed SEM" set (fab SEM, normal + 11 defect categories) as "links only; explicit reuse license not found", alongside Carinthia/Carinthia-S, WM-811K and MixedWM38. — [waferVLM data_sources/README](https://github.com/jasonjiang8866/waferVLM/blob/HEAD/data_sources/README.md)
- HF `yogeshn07/SEMICON-2026-Localization-DS5-v1` is a *specification* for a 100,000-image **synthetic** CD-SEM dataset (structures: dense L/S, contact, via, iso line, fin, gate, trench, STI...); its README says "No images exist yet — this directory is specified, not populated". Not a defect dataset. — [HF dataset card](https://huggingface.co/datasets/yogeshn07/SEMICON-2026-Localization-DS5-v1)

### Inferences
- For a PoC that must show real SEM imagery, Carinthia / Carinthia-S is the practical choice, but its integer class labels mean a VLM cannot be prompted with meaningful class names; the intern would need to write visual descriptions per class or treat it as few-shot visual matching.
- WM-811K (CC0) is the safest license for wafer-map work; MixedWM38 is the only verified multi-label semiconductor set but half of it is GAN-generated and its license is not open.
- Wafer maps are low-resolution categorical grids, which is very different from SEM/optical defect photos; results on them will not transfer to image-based inspection.

### Gaps
- WM-811K labeled-subset size (commonly quoted as ~172,950 labeled maps) was not on any page I opened — UNVERIFIED.
- No imec or Carl Zeiss public SEM defect dataset was found or opened; I cannot confirm one exists.
- No public lithography-hotspot/SEM line-space defect image dataset (e.g. ICCAD-2012 hotspot, LithoBench) was opened in this pass — not verified either way.
- IC packaging / X-ray datasets: none verified.
- IEEE DataPort "wafer surface defect" entries appeared in search results but were not opened; openness unknown.
- HF `wafervqaanon/MixedWM38-VQA` and others are gated, so file-level contents were not inspected (see Q3).

## Q2. Which general industrial defect datasets are standard, and which have defect-TYPE labels usable for multi-class classification?

### Takeaway
MVTec AD / AD 2 / LOCO, VisA and Real-IAD are anomaly-detection sets (train on good only; defect types exist as test-folder names but with few samples each), whereas NEU, GC10-DET, Magnetic Tile, DAGM, Severstal, DeepPCB and PKU-PCB are natively organised by defect type and suit multi-class labeling. KolektorSDD2 is binary good/defective only.

### Cited Findings
- **MVTec AD** — "over 5000 high-resolution images", 15 object/texture categories, pixel-precise anomaly annotations; CC BY-NC-SA 4.0, "not allowed to use the dataset for commercial purposes". — [MVTec AD page](https://www.mvtec.com/company/research/datasets/mvtec-ad). Categories (bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper) and per-defect-type test folders such as `broken_large` are visible in the MMAD layout. — [HF jiang-cc/MMAD](https://huggingface.co/datasets/jiang-cc/MMAD)
- **MVTec AD 2** — more than 8,000 high-resolution images, eight scenarios; pixel-precise GT public only for part of the test data (rest via evaluation server); CC BY-NC-SA 4.0. — [MVTec AD 2 page](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)
- **MVTec LOCO AD** — 3,644 images, five categories, structural + logical anomalies, pixel-precise GT; CC BY-NC-SA 4.0. — [MVTec LOCO page](https://www.mvtec.com/company/research/datasets/mvtec-loco). Category names (breakfast_box, juice_bottle, pushpins, screw_bag, splicing_connectors). — [HF jiang-cc/MMAD](https://huggingface.co/datasets/jiang-cc/MMAD)
- **VisA** — 12 subsets, 10,821 images (9,621 normal, 1,200 anomalous); per-subset "anomaly classes" count 4-9; repo code license Apache-2.0; 279 stars. — [GitHub amazon-science/spot-diff](https://github.com/amazon-science/spot-diff)
- **Real-IAD** — multi-view, real production line; eight defect types: pit, deformation, abrasion, scratch, damage, missing parts, foreign objects, contamination; downloads are `realiad_1024` (~53 GB) and `realiad_raw` (~507 GB); gated on HF with auto-approval. — [Real-IAD site](https://realiad4ad.github.io/Real-IAD/). License tag CC BY-NC-SA 4.0, "released for research purpose only". — [HF Real-IAD/Real-IAD](https://huggingface.co/datasets/Real-IAD/Real-IAD)
- **NEU surface defect database** (hot-rolled steel) — Kaggle copy: "Dataset for classifying 6 types of surface defects", license "Unknown", 28 MB. — [Kaggle kaustubhdikshit/neu-surface-defect-database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database). NEU-DET cleaned repack: 1,797 images after removing 3 duplicates (so 1,800 upstream), Pascal VOC boxes, upstream **has no stated license**, no official split; class names seen in the card include crazing, inclusion, patches, pitted_surface, scratches. — [HF KeenForgeAI/NEU-DET-corrected](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected)
- **GC10-DET** (steel sheet) — 3,570 grayscale images, ten defect types: punching, weld line, crescent gap, water spot, oil spot, silk spot, inclusion, rolled pit, crease, waist folding; box-level labels. — [Kaggle zhangyunsheng/defects-class-and-location](https://www.kaggle.com/datasets/zhangyunsheng/defects-class-and-location). Original repo offers only a Baidu Pan link, has no license file, 87 stars. — [GitHub lvxiaoming2019/GC10-DET](https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets)
- **Magnetic Tile** — "images of 6 common magnetic tile defects" with pixel-level ground truth; no license file; 229 stars. — [GitHub abin24/Magnetic-tile-defect-datasets.](https://github.com/abin24/Magnetic-tile-defect-datasets.)
- **DAGM 2007** — **synthetic** textured-surface defect dataset, weak (ellipse) labels; Kaggle copy licensed Community Data License Agreement - Sharing 1.0; 2.9 GB. — [Kaggle mhskjelvareid/dagm-2007-competition-dataset-optical-inspection](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection)
- **KolektorSDD2** — 356 defective + 2,979 defect-free images (train 246/2,085; test 110/894), ~230x630 px; CC BY-NC-SA 4.0, commercial use requires contacting the authors; binary only. — [ViCoS KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)
- **DeepPCB / PKU-Market-PCB** — 6 named defect types each (see Q1). — [DeepPCB](https://github.com/tangsanli5201/DeepPCB), [Kaggle PCB Defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- A maintained index of industrial AD datasets/papers (3,893 stars, pushed 2026-12-04). — [GitHub M-3LAB/awesome-industrial-anomaly-detection](https://github.com/M-3LAB/awesome-industrial-anomaly-detection)

### Inferences
- Best fits for a "classify the defect type" VLM PoC with named classes: NEU (6), GC10-DET (10), Magnetic Tile (6), DeepPCB (6), PKU-PCB (6). These have human-readable class names that can go straight into a prompt.
- MVTec AD/VisA can be turned into multi-class sets per product using the test-folder defect names, but each defect type has only a handful of images, so they are better for evaluation than training.
- Detection-style sets (NEU-DET, GC10, DeepPCB, PKU) can contain several boxes per image, so image-level labels may be multi-label; crop boxes to get single-label samples.

### Gaps
- **Severstal Steel Defect Detection**: the Kaggle competition page returned only its title; image count, 4-class structure and competition data rules are UNVERIFIED here. An HF copy exists by listing only ([HF Voxel51/severstal_steel_defects](https://huggingface.co/datasets/Voxel51/severstal_steel_defects)), card not read.
- Original **KolektorSDD (v1)** page not opened.
- NEU-CLS official page (Northeastern University) not opened; the sixth class name (rolled-in scale) and the 300-per-class figure were not visible in the excerpts I read.
- Magnetic Tile class names and DAGM's 10-class structure were not in the opened text.
- Real-IAD total image count and category count, MVTec AD 2 category names, and VisA's dataset (as opposed to code) license were not confirmed from opened text.

## Q3. Are there datasets that pair defect images with TEXT (captions, VQA, instructions)?

### Takeaway
Yes: general-industrial image-text resources are mature (MMAD, Defect Spectrum, Anomaly-Instruct-125k, AnomalyThink traces), and since 2026 there are semiconductor-specific ones, all on wafer maps rather than SEM (WaferSAGE Wafermap-VQA, MixedWM38-VQA, SemiFA-930). I found no verified public SEM image-text dataset.

### Cited Findings

**Semiconductor-specific**
- **WaferSAGE Wafermap VQA** — 15,253 rows; fields include image, label (list), question, reference_answer, rubric, must_hit / must_avoid, dimension, difficulty; covers defect type identification, spatial distribution, morphology description, root-cause hypothesis; produced by a **synthetic** (LLM) data-generation pipeline from wafer maps + labels; Apache-2.0; 8 MB download. — [HF Niraya666/WaferSAGE-Wafermap-VQA-Dataset](https://huggingface.co/datasets/Niraya666/WaferSAGE-Wafermap-VQA-Dataset). A fine-tuner reports the images are 52x52 wafer maps and that the `answer` column is the literal string "placeholder" in every row (use `reference_answer`). — [HF youknowho/qwen3vl-wafer-defect-lora](https://huggingface.co/youknowho/qwen3vl-wafer-defect-lora)
- **MixedWM38-VQA ("Wafer VQA Dataset")** — built on MixedWM38; two annotation styles (`tuple_generation` for GRPO-style training, `stepwise_reasoning` for SFT); size category 100K-1M; MIT; **manually gated** (access request needed); anonymous uploader; last modified 2026-05-07. — [HF wafervqaanon/MixedWM38-VQA](https://huggingface.co/datasets/wafervqaanon/MixedWM38-VQA)
- **SemiFA-930** — 930 defect images in nine classes, each paired with a structured failure-analysis narrative; images come from procedural synthesis, WM-811K and MixedWM38; narratives LLM-generated then reviewed (per search summary of the paper). — [arXiv 2604.13236](https://arxiv.org/abs/2604.13236). HF card: MIT; only the synthetic images are in the repo, WM-811K/MixedWM38 images must be fetched with scripts from the GitHub repo. — [HF ShivamChand/SemiFA-930](https://huggingface.co/datasets/ShivamChand/SemiFA-930)

**General industrial**
- **MMAD** (ICLR 2025) — 8,366 samples, 38 product classes from 4 public datasets (DS-MVTec, MVTec-LOCO, VisA, GoodsAD), 39,672 multiple-choice questions in 7 subtasks; also ships `domain_knowledge.json` and, since 2026-10-22, MMAD-BBox (5,076 localization annotations); 286 stars; repo pushed 2026-10-23. — [GitHub jam-cc/MMAD](https://github.com/jam-cc/MMAD). Images downloadable as zips; card says "for research use only". — [HF jiang-cc/MMAD](https://huggingface.co/datasets/jiang-cc/MMAD)
- **Defect Spectrum** (ECCV 2024) — re-annotation of MVTec AD, VISION, DAGM and Cotton-Fabric with per-image `caption/`, refined multi-class `mask/` and `rgb_mask/`; HF tag MIT; 139 stars. — [HF DefectSpectrum/Defect_Spectrum](https://huggingface.co/datasets/DefectSpectrum/Defect_Spectrum), [GitHub EnVision-Research/Defect_Spectrum](https://github.com/EnVision-Research/Defect_Spectrum)
- **VISION Datasets** — 14 industrial inspection datasets curated from Roboflow with polygon (instance-segmentation) labels; CC BY-NC 4.0; gated (form, auto); no text. — [HF VISION-Workshop/VISION-Datasets](https://huggingface.co/datasets/VISION-Workshop/VISION-Datasets)
- **Anomaly-Instruct-125k + VisA-D&R** (CVPR 2025, Anomaly-OV) — released 2025-04-25 with code; dataset obtained through download instructions linked from the project page; VisA-D&R benchmark on Google Drive. — [Project page](https://xujiacong.github.io/Anomaly-OV/), [GitHub honda-research-institute/Anomaly-OneVision](https://github.com/honda-research-institute/Anomaly-OneVision)
- **AnomalyThink-MMAD** — structured reasoning traces (`<think>`, `<location>` on a 3x3 grid, `<type>`, yes/no `<answer>`) for 8,293 MMAD images; images not included; CC BY-NC-SA 4.0; the card warns that training on it contaminates MMAD evaluation. — [HF aacudad/AnomalyThink-MMAD](https://huggingface.co/datasets/aacudad/AnomalyThink-MMAD)
- **AnomalyCoT** — train/test CSVs, CC BY-SA 4.0, multi-source industrial AD (mentions MPDD, NanoTwice, MSD). — [HF zhaolutuan/AnomalyCoT](https://huggingface.co/datasets/zhaolutuan/AnomalyCoT)
- **IMDD-1M** — README claims 1,240,379 image-text pairs, 63 industrial domains, 421 defect types, ~42-word descriptions, 512x512; repo MIT, 51 stars. — [GitHub NinaNeon/IMDD-1M](https://github.com/NinaNeon/IMDD-1M-Towards-Open-Vocabulary-Industrial-Defect-); paper abstract says 1,000,000 pairs (count conflict). — [arXiv 2512.24160](https://arxiv.org/abs/2512.24160)
- **UniPCB / PCB-GPT** — PCB vision-language benchmark, 14 inspection subtasks, 7 defect categories, 3 annotation scenarios; repo MIT, 16 stars. — [GitHub ffxx76/UniPCB](https://github.com/ffxx76/UniPCB); the paper says data/model "will" be released. — [arXiv 2601.19222](https://arxiv.org/abs/2601.19222)

### Inferences
- All three semiconductor image-text sets have machine-generated text over wafer maps; none provides human-written SEM defect descriptions. A PoC on SEM images will have to generate its own captions.
- Defect Spectrum's MIT tag covers the new annotations; the underlying MVTec images remain CC BY-NC-SA, so the bundle is not commercially clean.
- The WaferSAGE 52x52 image size matches MixedWM38's format, suggesting that is its source; not confirmed on the card excerpt.

### Gaps
- Anomaly-Instruct-125k exact size, composition and license were not on the opened pages; no HF dataset entry was found under that name.
- IMDD-1M and UniPCB: whether the actual data files are downloadable was not confirmed.
- SteelDefectX (steel vision-language benchmark) exists on HF with a CC BY 4.0 tag but an empty card; contents unverified. — [HF Zhaosxian/SteelDefectX](https://huggingface.co/datasets/Zhaosxian/SteelDefectX)
- Real-IAD_Variety / Real-IAD_D3 exist on HF (gated) but were not examined.

## Q4. Which GitHub / Hugging Face projects already do VLM/LLM-based defect labeling, and are there fine-tuned weights?

### Takeaway
There is one well-supported research line for general industrial inspection (MMAD benchmark, AD-Copilot, Anomaly-OV, AnomalyGPT, AnomalyCLIP) and a cluster of very small 2026 hobby/PoC repos doing exactly the wafer-map-plus-VLM task, mostly fine-tuning small Qwen VL models with LoRA; several publish weights. Nearly all semiconductor repos have 0-16 stars, so they are references, not dependencies.

### Cited Findings

**Semiconductor / wafer, VLM or LLM based**
- **jasonjiang8866/waferVLM** — MIT, 0 stars, pushed 2026-12-08. LoRA-tunes `Qwen/Qwen3.5-0.8B` to assign one of eight WM-811K pattern labels from a rendered wafer map; reports 70.27% accuracy / macro-F1 0.7119 on 148 maps from held-out lots vs 13.51% for the untuned model; includes a DINOv3 ViT-S/16 baseline, lot-disjoint evaluation protocol, and a `data_sources/` catalogue with download scripts for Carinthia-S. Highly reusable as a template. — [GitHub](https://github.com/jasonjiang8866/waferVLM)
- **broshenn/wafer-defect-vlm** — no license, 0 stars, pushed 2026-10-18. Qwen3.5-9B + ms-swift QLoRA SFT then GRPO on WM-811K bin maps, own benchmark `wafer_bench_v1`; author's conclusion: SFT lifted classification 21.4% → 62.3%, none of 10 RL runs significantly beat SFT. Docs in Chinese; images not included. — [GitHub](https://github.com/broshenn/wafer-defect-vlm)
- **yz847zzz/WaferDefectClassifier** — MIT, 0 stars, pushed 2026-05-16. ResNet18 confidence gate (macro-F1 0.9109 on WM-811K) → local Qwen2.5-VL-3B review of low-confidence samples → HTML report. — [GitHub](https://github.com/yz847zzz/WaferDefectClassifier)
- **Shivamckaushik/SemiFA** — MIT, 16 stars, pushed 2026-04-16. Four-agent LangGraph pipeline: DINOv2 classifier (9 classes) + LLaVA-1.6 narration, root cause, severity, recipe advice, PDF report; Colab notebook reproduces the paper; `src/` deployment layer was not exercised in the paper. — [GitHub](https://github.com/Shivamckaushik/SemiFA)
- **Haejyn/wafer-defect-agent** — MIT, 0 stars, pushed 2026-10-13. CNN classifier + OOD warning + Grad-CAM + similar-case retrieval on WM-811K, with a local LLM writing a cause-candidate card checked by code; README in Korean. LLM writes text, does not see the image. — [GitHub](https://github.com/Haejyn/wafer-defect-agent)
- **burcgokden/FabDefectTriage** — Apache-2.0, 0 stars, pushed 2026-07-20. LangGraph crew: ONNX ResNet-18 classifier → Chroma retrieval → LLM root-cause hypothesis → reporter, with human hand-off; MLflow lineage. — [GitHub](https://github.com/burcgokden/FabDefectTriage)
- **er-rahul-agarwal/wafer-defect-llm** — no license, 0 stars. ViT on MixedWM38 + Ollama tool-calling assistant; README says "Early development", setup still TODO. — [GitHub](https://github.com/er-rahul-agarwal/wafer-defect-llm)
- **Aneesh2208/WaferIQ** — 3 stars, no license. LLaMA 3 via LM Studio + TensorFlow.js on **simulated** wafers; not image labeling of real data. — [GitHub](https://github.com/Aneesh2208/WaferIQ)
- **Howard159357/sem-fm-bench** — MIT, 0 stars, pushed 2026-12-08. Benchmarks SAM2, DINOv2/v3, CLIP, MAE on the public Carinthia-S SEM images in few-label settings. Not a VLM-labeling repo but the only code found that targets public SEM defect data. — [GitHub](https://github.com/Howard159357/sem-fm-bench)
- Exist but have no README to assess: [plusye7/DDM_VLM](https://github.com/plusye7/DDM_VLM) ("DDM-VLM for mixed-type wafer defect recognition"), [leolin65/Mixed-WaferBinMapVQA](https://github.com/leolin65/Mixed-WaferBinMapVQA), [gutianen/llm_wafer_map_defect_detector](https://github.com/gutianen/llm_wafer_map_defect_detector) (one-line README).

**General industrial, VLM/MLLM based**
- **jam-cc/MMAD** — benchmark + evaluation code for MLLMs on industrial AD; supports Qwen2.5-VL; leaderboard added 2026-10-23; 286 stars; no license file detected. — [GitHub](https://github.com/jam-cc/MMAD)
- **jam-cc/AD-Copilot** — Apache-2.0, 74 stars, pushed 2026-04-25. MLLM for industrial AD via visual in-context comparison; README claims 82.3% on MMAD, weights on Hugging Face (2026-03), HF Space demo. — [GitHub](https://github.com/jam-cc/AD-Copilot)
- **honda-research-institute/Anomaly-OneVision (Anomaly-OV)** — Apache-2.0, 173 stars, last push 2025-04-29. LLaVA-OneVision-based zero-shot anomaly detection + reasoning; training/inference code. — [GitHub](https://github.com/honda-research-institute/Anomaly-OneVision)
- **AnomalyGPT** — ImageBind + Vicuna LVLM for industrial AD with localization; CC BY-NC-SA 4.0; delta weights on HF (28 likes). — [HF FantasticGNU/AnomalyGPT](https://huggingface.co/FantasticGNU/AnomalyGPT)
- **zqhang/AnomalyCLIP** — MIT, 686 stars. CLIP-based zero-shot anomaly detection (ICLR 2024); good/bad + localization, not defect-type naming. — [GitHub](https://github.com/zqhang/AnomalyCLIP)
- **wycliffeoleti/inspect-vlm** — MIT, 1 star. MSc thesis: QLoRA fine-tune of Qwen3-VL-4B on MVTec AD on an 8 GB GPU; F1 .876 zero-shot → .964 fine-tuned; pipeline covers mask-derived VQA generation, training, evaluation, Gradio demo, HF export; 173 unit tests. Clean end-to-end template. — [GitHub](https://github.com/wycliffeoleti/inspect-vlm)
- **AddisonTech/Vision_Inspect** — MIT, 1 star. FastAPI + React app that sends images to Ollama VLMs (qwen3vl:8b, internvl3:8b) and writes inspection reports. — [GitHub](https://github.com/AddisonTech/Vision_Inspect)
- Zero-shot CLIP defect-type classification exercises on MVTec hazelnut (many near-identical intern-assignment repos), e.g. [PrudhviGudla/CLIP-CPE-Zero-Shot-Defect-Classification](https://github.com/PrudhviGudla/CLIP-CPE-Zero-Shot-Defect-Classification) (description only read).

**Fine-tuned weights on Hugging Face**
- `youknowho/qwen3vl-wafer-defect-lora` — Qwen3-VL-4B-Instruct, LoRA r=16 merged, trained 3 epochs on WaferSAGE VQA (15,253 rows); eval loss 1.322 → 1.045; license field left unfilled by the author. — [HF](https://huggingface.co/youknowho/qwen3vl-wafer-defect-lora)
- `uttarasawant/adaption_wafersage_wafermap_vqa` — LoRA adapter for gemma-3-4b-it on the WaferSAGE VQA data; license "other". — [HF](https://huggingface.co/uttarasawant/adaption_wafersage_wafermap_vqa)
- `umairbinmansoor/unsloth_finetune_Semiconductor_Wafer` — Qwen3-VL-8B (Unsloth 4-bit) fine-tune, Apache-2.0; card gives no data or metrics. — [HF](https://huggingface.co/umairbinmansoor/unsloth_finetune_Semiconductor_Wafer)
- `aacudad/AnomalyThink-*` family (Qwen2.5-VL-7B, Qwen3-VL-8B, LLaVA-OneVision-7B; SFT / GRPO / KCR variants) — Apache-2.0; e.g. Qwen3-VL-8B-KCR scores 84.39 (DS-MVTec) / 76.63 (VisA) balanced accuracy vs 78.68 / 64.45 for the base model; GGUF quantizations exist. — [HF aacudad/AnomalyThink-Qwen3-VL-8B-KCR](https://huggingface.co/aacudad/AnomalyThink-Qwen3-VL-8B-KCR)
- `megatharun/Weld-Defects-Qwen3-VL-8B-Instruct-Q4_K_M` — not fine-tuned: stock Qwen3-VL-8B GGUF with decision-tree system prompts for weld radiographs; Apache-2.0. Useful as a prompt-only example. — [HF](https://huggingface.co/megatharun/Weld-Defects-Qwen3-VL-8B-Instruct-Q4_K_M)
- `Makatia/semiconductor-defect-classifier` — DINOv2 prototypical network (few-shot), MIT, trained on a "custom" dataset; not a VLM. — [HF](https://huggingface.co/Makatia/semiconductor-defect-classifier)
- `ChenWeiLi/Anomaly_OV_0.5B` — Apache-2.0, empty card; provenance unverified. — [HF](https://huggingface.co/ChenWeiLi/Anomaly_OV_0.5B)

### Inferences
- The recurring recipe across independent 2026 repos is: render wafer map → small Qwen VL model + LoRA/QLoRA SFT → evaluate on lot-disjoint split. Two repos independently report untuned small VLMs near chance on wafer maps (13.5% and 21.4%) and 62-70% after SFT, still below a plain CNN (macro-F1 ~0.85-0.91), so a hybrid "CNN classifies, VLM explains/reviews" design is the pattern most of them converge on.
- For an intern PoC the most reusable starting points are waferVLM (wafer maps, tiny model, careful eval) and inspect-vlm (photo-style defects, 8 GB GPU, full pipeline); MMAD is the ready-made evaluation harness.
- No repo was found that fine-tunes or evaluates a VLM on real SEM defect images with public data.

### Gaps
- AD-Copilot's exact HF model ID and license of the weights were not opened.
- AnomalyGPT's GitHub repo returned "Moved Permanently" from the API under CASIA-IVA-Lab; current star count not verified.
- The official WaferSAGE code repository was not located (a GitHub search for "WaferSAGE" returned nothing relevant).
- GitHub search was keyword-based and unauthenticated; small repos with non-English or unusual names may be missed.

## Q5. Commercial-friendly vs research-only licenses

### Takeaway
Clearly permissive: WM-811K (CC0), Carinthia and Carinthia-S (CC BY 4.0), DeepPCB (MIT), WaferVista (CC BY 4.0), WaferSAGE VQA (Apache-2.0), SemiFA-930 (MIT). Clearly non-commercial: all MVTec sets, KolektorSDD2, Real-IAD, VISION, MMAD and anything derived from them. A large middle group (NEU, GC10-DET, Magnetic Tile, PKU-PCB, MixedWM38) has no stated license at all.

### Cited Findings
- CC0: WM-811K. — [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- CC BY 4.0: Carinthia, Carinthia-S. — [Zenodo 10715190](https://zenodo.org/records/10715190), [Zenodo 16895427](https://zenodo.org/records/16895427); WaferVista. — [HF](https://huggingface.co/datasets/JJ01X/WaferVista)
- MIT: DeepPCB. — [GitHub](https://github.com/tangsanli5201/DeepPCB); SemiFA-930. — [HF](https://huggingface.co/datasets/ShivamChand/SemiFA-930); MixedWM38-VQA annotations (gated). — [HF](https://huggingface.co/datasets/wafervqaanon/MixedWM38-VQA)
- Apache-2.0: WaferSAGE Wafermap VQA. — [HF](https://huggingface.co/datasets/Niraya666/WaferSAGE-Wafermap-VQA-Dataset)
- CDLA-Sharing 1.0 (share-alike on data, commercial use not prohibited): DAGM 2007 Kaggle copy. — [Kaggle](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection)
- CC BY-NC-SA 4.0 (no commercial use): MVTec AD, MVTec AD 2, MVTec LOCO. — [AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2), [LOCO](https://www.mvtec.com/company/research/datasets/mvtec-loco); KolektorSDD2. — [ViCoS](https://www.vicos.si/resources/kolektorsdd2/); Real-IAD. — [HF](https://huggingface.co/datasets/Real-IAD/Real-IAD); AnomalyGPT weights. — [HF](https://huggingface.co/FantasticGNU/AnomalyGPT)
- CC BY-NC 4.0: VISION Datasets. — [HF](https://huggingface.co/datasets/VISION-Workshop/VISION-Datasets)
- "Research use only": MMAD bundle. — [HF jiang-cc/MMAD](https://huggingface.co/datasets/jiang-cc/MMAD); described as CC BY-NC-SA 4.0 by a derivative card. — [HF aacudad/AnomalyThink-MMAD](https://huggingface.co/datasets/aacudad/AnomalyThink-MMAD)
- No license stated upstream: NEU-DET and PKU-Market-PCB ("The original authors have never declared a license... verify before commercial use"). — [NEU-DET-corrected](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected), [PKU-Market-PCB-corrected](https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected); GC10-DET and Magnetic Tile repos have no license file. — [GC10-DET](https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets), [Magnetic Tile](https://github.com/abin24/Magnetic-tile-defect-datasets.); MixedWM38 is "Data files © Original Authors" on Kaggle and has no license in its GitHub repo. — [Kaggle](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets), [GitHub](https://github.com/Junliangwangdhu/WaferMap)

### Inferences
- A commercially clean PoC stack is possible: WM-811K + Carinthia/Carinthia-S + DeepPCB for images, WaferSAGE VQA for text supervision, and Apache/MIT code (waferVLM, inspect-vlm, Anomaly-OV, AD-Copilot code).
- Derived sets inherit upstream terms: SemiFA-930 and WaferSAGE/MixedWM38-VQA draw on MixedWM38, whose license is not open, so their permissive tags cover the new annotations rather than guaranteeing the images.
- "No license" is not permission; NEU / GC10 / Magnetic Tile / PKU-PCB are fine for an internal research demo but should be flagged before any product use.

### Gaps
- VisA's dataset license was not visible in the README excerpt I read (the repo's code license is Apache-2.0); confirm on the repo before relying on it.
- Severstal competition data terms not verified.
- Licenses for Anomaly-Instruct-125k, IMDD-1M data and UniPCB data were not found on opened pages.
- This is a reading of license tags, not legal advice; uploader-applied tags on HF mirrors (e.g. CC BY 4.0 on a MixedWM38 mirror) can contradict the original source.
