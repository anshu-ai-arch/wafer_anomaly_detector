import numpy as np
from PIL import Image, ImageDraw

from specagent.measure import as_text, estimate_mask, measure_mask, sem_measurements, wafer_measurements


def test_line_has_high_aspect_ratio_and_disc_is_round():
    m = np.zeros((200, 200), bool)
    m[100:104, 20:180] = True                      # 160 x 4 line
    line = measure_mask(m)
    assert 30 < line["aspect_ratio"] < 50
    yy, xx = np.mgrid[:200, :200]
    disc = measure_mask((yy - 100) ** 2 + (xx - 100) ** 2 < 40 ** 2)
    assert disc["aspect_ratio"] < 1.1 and disc["solidity"] > 0.9


def test_rotated_line_aspect_is_rotation_invariant():
    im = Image.new("L", (300, 300)); d = ImageDraw.Draw(im)
    d.line([(30, 30), (270, 270)], fill=255, width=5)
    r = measure_mask(np.array(im) > 0)
    assert r["aspect_ratio"] > 25 and 40 < r["orientation_deg"] < 50


def test_estimate_mask_finds_dark_blob_and_nothing_on_flat_noise():
    rng = np.random.default_rng(0)
    g = 128 + rng.normal(0, 3, (256, 256))
    assert measure_mask(estimate_mask(g.copy())).get("n_regions", 0) == 0 or \
        measure_mask(estimate_mask(g.copy()))["area_fraction"] < 0.002
    g[100:130, 60:200] -= 60                        # elongated dark defect
    est = measure_mask(estimate_mask(g))
    assert est["found"] and est["aspect_ratio"] > 2.5
    assert "length:width" in as_text(sem_measurements(Image.fromarray(g.clip(0, 255).astype("uint8"))), "sem")


def _wafer(n=41):
    yy, xx = np.mgrid[:n, :n]
    r = np.sqrt((yy - n // 2) ** 2 + (xx - n // 2) ** 2) / (n // 2)
    wm = np.where(r <= 1, 1, 0)
    return wm, r, yy, xx


def test_wafer_center_ring_and_edge_patterns():
    wm, r, yy, xx = _wafer()
    centre = wm.copy(); centre[(r < 0.25)] = 2
    c = wafer_measurements(centre)["clusters"][0]
    assert c["contains_centre"] and not c["touches_edge"]

    ring = wm.copy(); ring[(r > 0.92) & (r <= 1)] = 2
    m = wafer_measurements(ring)
    assert m["clusters"][0]["touches_edge"] and m["clusters"][0]["angular_span_deg"] > 300
    assert m["radial_fail_rate"][-1] > m["radial_fail_rate"][0]

    edge = wm.copy(); edge[(r > 0.8) & (r <= 1) & (xx > 33)] = 2   # one side only
    e = wafer_measurements(edge)["clusters"][0]
    assert e["touches_edge"] and e["angular_span_deg"] < 180

    scratch = wm.copy(); scratch[20, 5:36] = 2
    s = wafer_measurements(scratch)["clusters"][0]
    assert s["aspect_ratio"] > 10
    assert "Cluster 1" in as_text(wafer_measurements(scratch), "wafer")
