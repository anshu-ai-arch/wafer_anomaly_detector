import numpy as np
import pytest
from specagent.segmentation import PixelSegmenter, features


def test_cpu_segmenter_recovers_unseen_thin_line_and_rejects_clean_noise():
    rng = np.random.default_rng(7)
    pairs = []
    for i in range(8):
        image = rng.normal(120, 2, (48, 48))
        mask = np.zeros((48, 48), bool)
        if i % 2:
            mask[20:23, 5:43] = True
            image[mask] -= 40
        pairs.append((image, mask))
    model = PixelSegmenter().fit(pairs, 100)
    query = rng.normal(125, 2, (48, 48))
    assert not model.mask(model.score(query), .5).any()
    query[25:28, 8:40] -= 40
    pred = model.mask(model.score(query), .5)
    assert pred[25:28, 8:40].mean() > .8


def test_features_reject_nonfinite_image():
    with pytest.raises(ValueError):
        features(np.full((8, 8), np.nan))
