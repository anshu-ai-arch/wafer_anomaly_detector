# Frozen ridge live demo

The Kaggle CPU freeze run reproduced all 1,614 historical case records exactly,
including score distributions, labels and review routes. This is deterministic
reproduction of the prior experiment; it is not fresh-lot validation.

- Candidate accuracy: 1,457/1,614 (90.27%).
- Accepted accuracy: 894/938 (95.31%).
- Reviewed: 676/1,614 (41.88%).
- Frozen checkpoint: `artifacts/ridge/ridge_model.joblib`, approximately 9 MB.
- Artifact fingerprint and sklearn version are verified before loading.
- Model fitting and dataset loading run on Kaggle CPU. Local inference uses two threads.
- Local suite: 51 existing tests pass; the new live feature-order/response test passes.
- Browser-tested synthetic scratch: Scratch model score 56.3%, routed to review.
- Repeated local inference produced identical records in the matching sklearn environment.

The interface uses a forest-green, ivory and copper palette. It displays the
native bin map, multiscale Hessian ridge response, model scores, frozen route,
and a human review proposal. Export preserves the original case separately.
Review proposals are local and require export; they do not replace the existing
independent approval ledger. Scores are explicitly labelled as model scores.

Start with the command in the README and open http://127.0.0.1:8766.
Use a JSON matrix or an object containing `map`. The built-in synthetic map is
clearly identified as illustrative. Real benchmark maps remain on Kaggle.
