import numpy as np

from specagent.wafer_scratch import _seeded_ridges, scratch_ridge_features


def test_hysteresis_preserves_connected_weak_pixels_only():
    strength = np.array([[.09, .04, .03, 0, .04], [0, 0, 0, 0, .03]])
    kept = _seeded_ridges(strength, low=.025, high=.07)
    assert kept.tolist() == [[True, True, True, False, False], [False] * 5]


def test_hysteresis_appends_features_without_changing_ridge():
    wafer = np.ones((35, 35), dtype=int)
    wafer[17, 6:29] = 2
    wafer[17, 15:17] = 1
    baseline = scratch_ridge_features(wafer)
    connected = scratch_ridge_features(wafer, hysteresis=True)
    np.testing.assert_array_equal(connected[:len(baseline)], baseline)
    assert connected[len(baseline)] > 0


def test_hysteresis_never_grows_outside_valid_die_mask(monkeypatch):
    from specagent import wafer_scratch

    y, x = np.ogrid[-15:16, -15:16]
    mask = x*x + y*y <= 100
    wafer = mask.astype(int)
    wafer[15, 6:25] = 2
    original = wafer_scratch._seeded_ridges

    def check(strength, low, high):
        allowed = np.pad(mask, 1)
        assert not strength[~allowed].any()
        kept = original(strength, low, high)
        assert not kept[~allowed].any()
        return kept

    monkeypatch.setattr(wafer_scratch, "_seeded_ridges", check)
    wafer_scratch.scratch_ridge_features(wafer, hysteresis=True, low_ratio=.65)
