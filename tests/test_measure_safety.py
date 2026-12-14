import numpy as np

from specagent.measure import estimate_mask_fast, sem_measurements, as_text, ReferenceMaskEstimator
import pytest


def test_candidate_preserves_thin_line():
    image = np.full((128, 128), 128.)
    image[64, 16:112] = 50
    mask = estimate_mask_fast(image)
    assert mask[64, 16:112].all()
    assert not estimate_mask_fast(np.full((128, 128), 128.)).any()


def test_estimated_and_oracle_measurements_cannot_authorize_rules():
    image = np.full((128, 128), 128.)
    image[64:68, 16:112] = 50
    result = sem_measurements(image, image < 100, estimator=estimate_mask_fast)
    assert result["estimated"]["found"]
    assert not result["estimated"]["reliable_for_rules"]
    assert not result["oracle"]["reliable_for_rules"]
    assert "Unverified" in as_text(result, "sem")
    assert "does not establish absence" in as_text(
        sem_measurements(np.full((32, 32), 128.), estimator=estimate_mask_fast), "sem")


def test_reference_background_removes_repeated_border_and_retains_new_line():
    rng = np.random.default_rng(3)
    background = np.full((128, 128), 128.)
    background[:8] -= 30
    refs = [background + rng.normal(0, 1, background.shape) for _ in range(20)]
    estimator = ReferenceMaskEstimator().fit(refs)
    assert not estimator(background).any()
    query = background.copy()
    query[64, 16:112] -= 20
    assert estimator(query)[64, 16:112].all()
    assert not sem_measurements(query, estimator=estimator)["estimated"]["reliable_for_rules"]
    with pytest.raises(ValueError):
        estimator(np.zeros((64, 64)))


def test_reviewed_mask_provides_numeric_evidence_only_when_region_exists():
    from specagent.measure import reviewed_mask_measurements
    from specagent.rules import evaluate_rule

    rule = dict(id="scratch-length", field="aspect_ratio", op=">", threshold=5, unit="ratio")
    mask = np.zeros((40, 40), dtype=bool)
    assert evaluate_rule(rule, reviewed_mask_measurements(mask, review_id="review-1"))["outcome"] == "unknown"
    mask[18:20, 3:37] = True
    evidence = reviewed_mask_measurements(mask, review_id="review-2")
    assert evidence["review_id"] == "review-2"
    assert evaluate_rule(rule, evidence)["outcome"] == "pass"
    with pytest.raises(ValueError):
        reviewed_mask_measurements(mask, review_id="")
    with pytest.raises(ValueError):
        reviewed_mask_measurements(mask.astype(int) * 255, review_id="review-3")
