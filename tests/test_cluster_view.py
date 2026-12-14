import numpy as np
from specagent.cluster_view import COLORS, render_clusters


def test_cluster_view_preserves_singletons_and_orders_components():
    wm = np.ones((12, 12), dtype=int)
    wm[0, 0] = 0
    wm[1:3, 1:4] = 2
    wm[7:9, 7:9] = 2
    wm[11, 11] = 2
    image = render_clusters(wm, size=12)
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert image.getpixel((1, 1)) == COLORS[0]
    assert image.getpixel((7, 7)) == COLORS[1]
    assert image.getpixel((11, 11)) == (75, 75, 75)


def test_rectangular_wafer_view_does_not_stretch_dies():
    image = render_clusters(np.ones((2, 4), dtype=int), size=8)
    assert image.getpixel((0, 1)) == (255, 255, 255)
    assert image.getpixel((0, 2)) == (212, 212, 212)
    assert image.getpixel((7, 5)) == (212, 212, 212)
    assert image.getpixel((7, 6)) == (255, 255, 255)
