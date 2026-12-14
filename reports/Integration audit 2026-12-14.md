# Integration audit — 14 December 2026

## Connected paths

- The image CLI creates one `Orchestrator` for each batch and preserves case files, measurements, novelty, numeric checks, review reasons, and human correction metadata.
- The wafer CLI path is now explicit. `--wafer-scores` and `--wafer-thresholds` load a separately evaluated frozen score manifest into `SavedScoreWaferCandidate`; wafer-map evidence then uses the same orchestrator review path.
- Approved wafer maps and reviewed SEM masks remain trusted evidence. Unverified SEM evidence continues to route to review.
- The optional Loc verifier remains fail-closed and review-only. It cannot overwrite a baseline label.
- The local suite passes 51/51 tests, including the new saved-score CLI/orchestrator wiring test.

## Deliberate boundaries

- The repository does not contain raw datasets, model weights, credentials, or a production checkpoint. A score manifest must be supplied by an evaluated checkpoint.
- Geometry + ridge is the strongest evaluated WM-811K candidate at 90.27% label accuracy, but ridge-specific thresholds still need fresh-lot validation before becoming the default policy.

## Conclusion

The codebase is organized around a small reusable package, explicit definition packs, reproducible experiments, tests, and reports. The standard CLI and API now share the same orchestrator wiring for both image and wafer evidence. The remaining production task is artifact management and fresh-lot validation, not a hidden disconnected code path.
