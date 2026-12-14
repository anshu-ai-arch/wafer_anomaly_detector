# Integration audit — 13 December 2026

## Verified

- Local suite: 50/50 tests passed.
- `Orchestrator` accepts a `WaferCandidate` and records wafer classifier decisions, numeric checks, review reasons, and case files. Unit tests cover the injected wafer path, malformed wafer review, class thresholds, score margin, and the optional Loc verifier fail-closed behavior.
- `pipeline.py` accepts approved wafer-map measurements and `--input-kind sem`; unverified SEM evidence routes to review. The CLI exposes case logging, batch memory, novelty threshold, and the human correction workflow through separate review commands.
- The saved pairwise Loc fallback has 1,614 unique historical cases. Its before-labels and before-routes match the frozen stress records case by case. All 26 changed routes are review-only. Six true Loc errors were caught; no label was overridden. The report and case file agree on the 455 reviewed maps.

## Deployment gaps

- The main `specagent.pipeline` CLI does not construct or load a `WaferCandidate`. Passing a wafer map in `--measurement-inputs` supplies numeric evidence, but the CLI still calls the VLM labeler. The evaluated wafer geometry classifier is therefore integrated at the `Orchestrator` API and experiment level, not in the standard CLI path.
- No saved trained wafer geometry checkpoint or serialized pairwise Loc checker exists in `results/`. The pairwise experiment falls back to calibration-only training and cannot be replayed as a frozen deployment artifact.
- The pairwise Loc review cutoff was selected by lot-grouped out-of-fold scores on the 825-map calibration cohort. Its 96.46% accepted accuracy is from the previously used 1,614-map historical test. Fresh lots have not validated this checker.
- The pairwise checker uses the geometry-only Loc stress baseline (90.09% candidate accuracy). The geometry-plus-ridge 90.27% candidate experiment has no matching strict review-policy evaluation or checkpoint here. Combining those two numbers as one deployed system would be incorrect.
- The `--input-kind sem` switch is required for the CLI to route SEM images without approved evidence to review. The default `unspecified` mode cannot infer that an image is SEM.

## Audit conclusion

The reusable components and existing safety routes work in local tests. The complete WM-811K geometry-plus-ridge plus pairwise Loc system is not a packaged, calibrated end-to-end CLI deployment. Keep the optional Loc checker off until a frozen artifact and fresh-lot evaluation exist.
