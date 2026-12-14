"""Wafer map view highlighting the largest connected failure clusters."""
import numpy as np
from PIL import Image
from scipy import ndimage

from .measure import EIGHT

COLORS = ((180, 24, 42), (0, 98, 170), (114, 58, 155),
          (223, 125, 0), (0, 118, 82))
LEGEND = (
    "Wafer bin map. White is outside the wafer, light grey is passing, "
    "dark grey is other failing dies. The largest connected failure clusters "
    "are highlighted in descending size: red, blue, purple, orange, green."
)


def render_clusters(wafer_map, size=448, min_cluster=3):
    """Highlight up to five 8-connected groups without removing failed dies."""
    wm = np.asarray(wafer_map)
    if wm.ndim != 2 or not wm.size or not np.isin(wm, [0, 1, 2]).all():
        raise ValueError("expected a nonempty 2D wafer map with bins 0, 1, or 2")
    if size < 1 or min_cluster < 1:
        raise ValueError("size and min_cluster must be positive")
    image = np.asarray([(255, 255, 255), (212, 212, 212), (75, 75, 75)],
                       dtype=np.uint8)[wm.astype(int)]
    labels, count = ndimage.label(wm == 2, EIGHT)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ids = sorted(range(1, count + 1), key=lambda i: (-sizes[i], i))
    for rank, component in enumerate(ids[:len(COLORS)]):
        if sizes[component] < min_cluster:
            break
        image[labels == component] = COLORS[rank]
    height, width = wm.shape
    scale = size / max(height, width)
    rendered = Image.fromarray(image).resize((max(1, round(width * scale)),
                                              max(1, round(height * scale))), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(rendered, ((size - rendered.width) // 2, (size - rendered.height) // 2))
    return canvas
