import numpy as np
from specagent.live_demo import FrozenRidge, ridge_view
from specagent.wafer_geometry import wafer_features
from specagent.wafer_scratch import scratch_ridge_features


def test_live_inference_uses_evaluated_feature_order():
    wafer = np.ones((20, 20), dtype=int)
    wafer[8, 3:17] = 2
    expected = np.r_[wafer_features(wafer, local_clusters=True), scratch_ridge_features(wafer)]
    class Model:
        classes_ = ['Scratch', 'Loc']
        def predict_proba(self, values):
            np.testing.assert_array_equal(values[0], expected)
            return np.array([[.9, .1]])
    result = FrozenRidge(Model(), .95).label(wafer, None, 'wafer')
    assert result['predicted_classes'] == ['Scratch']
    assert result['needs_review']
    response = np.array(ridge_view(wafer))
    assert response.shape == wafer.shape
    assert np.isfinite(response).all() and response.max() > 0
