# Wafer Anomaly Detector

An open-source, review-first system for semiconductor wafer-map and defect-image analysis. It combines written defect definitions, geometry features, optional model scores, numeric rules, and a human approval workflow into auditable case files.

## What it does

- Classifies WM-811K wafer maps across nine defect classes.
- Extracts wafer geometry, connected-component, radial, cluster, and scratch-ridge features.
- Routes uncertain cases to review using class-specific confidence and margin gates.
- Keeps unverified SEM measurements in review until an engineer approves evidence.
- Applies numeric defect rules only to trusted evidence such as an approved mask or wafer-bin map.
- Logs model output, evidence, rules, review reasons, retrieval, novelty, and correction history per case.
- Supports immutable correction proposals, independent approval, and offline review pages.

## Current benchmark results

All figures below are on the fixed 1,614-map WM-811K test split and are documented in [`reports/Evaluation report.md`](reports/Evaluation%20report.md).

| Model/policy | Label accuracy | Auto-accept accuracy | Review coverage |
|---|---:|---:|---:|
| Geometry baseline with strict policy | 90.09% | 96.03% | 26.58% |
| Geometry + ridge candidate with strict policy | **90.27%** | 95.31% | 41.88% |

Geometry + ridge is the current best model candidate. The older geometry policy remains the operational default until ridge-specific thresholds are calibrated on fresh, unseen lots. The pairwise Loc checker is opt-in review routing; it does not overwrite model labels.

The latest local suite passes 51/51 tests. Raw datasets, model weights, and generated Kaggle outputs are intentionally not stored in this repository.

## Architecture

```text
definition pack + reference examples
              │
              ▼
     labeler / wafer candidate
              │
              ▼
        orchestrator
       ┌──────┼────────┐
       ▼      ▼        ▼
   evidence  rules   review gate
       │      │        │
       └──────┴────────┘
              ▼
       auditable case file
```

For image batches, `specagent.pipeline` runs the labeler and orchestrator. For wafer maps, the `Orchestrator` API accepts a `WaferCandidate` and records geometry scores and review decisions. SEM batches should use `--input-kind sem`; images without approved measurement evidence then route to review.

The standard CLI can replay a separately evaluated frozen wafer candidate through the same orchestrator. Supply a JSON score manifest and calibrated thresholds together:

```bash
python -m specagent.pipeline --images wafer_images/ \
  --pack definitions/wm811k/cards.json --measurement-inputs wafer_evidence.json \
  --wafer-scores frozen_scores.json --wafer-thresholds thresholds.json \
  --out wafer_labels.jsonl --case-log wafer_cases.jsonl
```

`frozen_scores.json` maps each filename to a full class-probability object. The CLI validates the score distribution, preserves the candidate label, and applies review routing through `Orchestrator`; it never retrains or silently creates a checkpoint.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install pytest
```

Model inference additionally needs a compatible PyTorch and Transformers installation. The default VLM is `Qwen/Qwen3.5-4B`; weights are downloaded at runtime and are not committed here.

## Command guide

### Local live inspection demo

After freezing the evaluated checkpoint on Kaggle CPU and downloading its
`ridge_model.joblib` and `ridge_manifest.json` into `artifacts/ridge/`, run:

```bash
python -m venv --system-site-packages .venv-demo
.venv-demo/bin/python -m pip install scikit-learn==1.6.1
.venv-demo/bin/python -m specagent.live_demo --artifacts artifacts/ridge --port 8766
```

Open http://127.0.0.1:8766. Upload a JSON bin map (`0` outside,
`1` passing, `2` failing), or use the explicitly marked synthetic example.
The server extracts geometry and ridge/strip features and performs actual
CPU model inference. It displays the ridge response, model scores, frozen
review decision and a separate human review proposal. Export the case JSON
to retain the proposal; it is not an approved correction or a shared review
database. Only load your own trusted joblib artifact.

Three curated historical WM-811K examples are available after exporting them
with the CPU-only command below. This downloads only three small bin maps,
not the complete dataset. They are illustrative examples, not new validation.

```bash
python tools/kaggle_run.py experiments/wafer_demo_examples.py \
  --name specagent-wm-demo-examples --datasets qingyi/wm811k-wafer-map \
  --kernels anshutiwari70/specagent-wm-ridge-demo-freeze \
  --out artifacts/demo --no-gpu
```

The UI offers Clear defect (row 14046, Edge-Ring, accepted), Scratch (row 599,
accepted), and Ambiguous Loc (row 643058, predicted none at 23.7%, review).
All three local predictions matched their frozen Kaggle scores and routes.
For a call, run Clear defect first, Scratch second to explain ridge evidence,
and Loc last to demonstrate review and a separate correction proposal. Export
the Loc case JSON to show that the original prediction remains intact.
The two 100% tree scores on the clear examples are model scores, not certainty
guarantees. The review proposal requires independent approval outside this UI.

To create the artifact without local training:

```bash
python tools/kaggle_run.py experiments/wafer_ridge_strict_eval.py \
  --name specagent-wm-ridge-demo-freeze --datasets qingyi/wm811k-wafer-map \
  --out artifacts/ridge --no-gpu
```

Run these commands from the repository root after activating the virtual environment:

| Goal | Command |
|---|---|
| Install the package | `pip install -e .` |
| Run all local checks | `pytest -q` |
| Inspect CLI options | `python -m specagent.pipeline --help` |
| Label ordinary images | `python -m specagent.pipeline --images IMAGES --pack PACK --examples EXAMPLES --out labels.jsonl` |
| Label SEM images safely | Add `--input-kind sem` to the image command; missing approved evidence goes to review |
| Run a frozen wafer candidate | Add `--measurement-inputs EVIDENCE.json --wafer-scores SCORES.json --wafer-thresholds THRESHOLDS.json` |
| Check numeric rules | `python -m specagent.rule_check --card CARD.json --wafer-map MAP.json` |
| Export a review page | `python -m specagent.review_report batches.sqlite demo review.html` |
| Propose a correction | `python -m specagent.review_cli batches.sqlite demo IMAGE propose --pack PACK --label LABEL --reviewer NAME --reason REASON` |
| Approve a correction | `python -m specagent.review_cli batches.sqlite demo IMAGE approve VERSION --approver NAME --reason REASON` |
| Run the CPU ridge evaluation | `python tools/kaggle_run.py experiments/wafer_ridge_strict_eval.py --name wafer-ridge-strict --datasets qingyi/wm811k-wafer-map --out results/wafer_ridge_strict --no-gpu` |

The image and wafer commands both end in the same `Orchestrator` case-file path. The wafer command uses a frozen score manifest; it does not train a model. The Kaggle command is for evaluation and requires Kaggle authentication.

## Run an image batch

```bash
python -m specagent.pipeline \
  --images my_images/ \
  --pack definitions/carinthia_s/cards.json \
  --examples my_examples/ \
  --shortlist 2 \
  --case-log cases.jsonl \
  --out labels.jsonl
```

For SEM images without approved masks, add `--input-kind sem`.

## Trusted measurements and numeric rules

Approved evidence is supplied by a JSON manifest keyed by image filename:

```json
{
  "wafer.png": {"kind": "wafer_map", "map": [[0, 1], [2, 1]]},
  "sem.png": {"kind": "reviewed_mask", "review_id": "CASE-42", "mask": [[0, 1], [0, 0]]}
}
```

Unverified SEM evidence is represented as `{"kind": "unverified_sem"}` and remains review-only.

## Human review and corrections

```bash
python -m specagent.review_report batches.sqlite demo review.html
python -m specagent.review_cli batches.sqlite demo sem.png propose \
  --pack definitions/carinthia_s/cards.json --label Particle \
  --reviewer Engineer --reason "Visual inspection"
python -m specagent.review_cli batches.sqlite demo sem.png approve 1 \
  --approver Lead --reason "Confirmed"
```

Original case records remain immutable. Corrections are stored as versioned proposals and approval decisions.

## Tests

```bash
pytest -q
```

## Repository layout

- `specagent/` — package code, orchestrator, measurement, rules, review, and wafer geometry.
- `definitions/` — defect cards and class definitions.
- `experiments/` — reproducible CPU/Kaggle evaluation scripts.
- `tests/` — unit and integration tests.
- `reports/` — benchmark results, design notes, and integration audit.
- `demo/` — demo notebook source.

## Reproducing Kaggle experiments

```bash
python tools/kaggle_run.py experiments/wafer_ridge_strict_eval.py \
  --name wafer-ridge-strict --datasets qingyi/wm811k-wafer-map \
  --out results/wafer_ridge_strict --no-gpu
```

Raw data and model weights stay on Kaggle; only result files are downloaded.

## Data, licenses, and limitations

WM-811K and Carinthia-S retain their original dataset licenses. Do not commit proprietary wafer images, customer masks, credentials, API tokens, or model weights. This is a research prototype. Ridge-specific fresh-lot calibration and a serialized production checkpoint are still required before making geometry + ridge the default production path.
