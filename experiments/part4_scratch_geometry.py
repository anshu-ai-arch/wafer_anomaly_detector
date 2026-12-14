"""CPU scratch geometry development. Uses reference training and calibration only."""
import json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from specagent.datasets import CarinthiaS
from specagent.measure import measure_mask
from specagent.segmentation import PixelSegmenter


def central_ratio(mask, trim):
    """PCA spans after trimming projection tails to limit stray pixels."""
    lab, n = ndi.label(mask, np.ones((3, 3)))
    if not n:
        return 0.
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    points = np.column_stack(np.where(lab == counts.argmax())).astype(float)
    if len(points) < 2:
        return 1.
    points -= points.mean(axis=0)
    _, axes = np.linalg.eigh(points.T @ points)
    projections = points @ axes
    low, high = np.quantile(projections, [trim, 1-trim], axis=0)
    width, length = high-low+1
    return float(length/width)


def section_ratio(mask):
    """Estimate width from the median populated cross-section of the component."""
    lab, count = ndi.label(mask, np.ones((3, 3)))
    if not count:
        return 0.
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    points = np.column_stack(np.where(lab == sizes.argmax())).astype(float)
    if len(points) < 3:
        return 1.
    points -= points.mean(axis=0)
    _, axes = np.linalg.eigh(points.T @ points)
    minor, major = (points @ axes).T
    low, high = np.quantile(major, [.025, .975])
    edges = np.linspace(low, high, 13)
    widths = []
    for start, end in zip(edges[:-1], edges[1:]):
        section = minor[(major >= start) & (major < end)]
        if len(section) >= 3:
            lo, hi = np.quantile(section, [.05, .95])
            widths.append(hi-lo+1)
    if len(widths) < 8:
        return central_ratio(mask, .025)
    return float((high-low+1)/np.median(widths))


def main():
    ds = CarinthiaS()
    def pair(i):
        im = ds.m.open_image(ds._paths[i])
        with Image.open(ds._masks[i]) as image:
            gt = np.asarray(image.convert("L"))[:, :im.width] > 0
        return im, gt
    refs = ds.items[ds.items.split == "ref"]
    train = [i for _, g in refs.groupby("label") for i in
             g.sample(min(40, len(g)), random_state=42).id]
    model = PixelSegmenter().fit(pair(i) for i in train)
    rows = []
    calib = ds.items[ds.items.split == "calib"]
    for i, row in enumerate(calib.itertuples(index=False)):
        im, gt = pair(row.id)
        oracle = measure_mask(gt).get("aspect_ratio", 0.)
        score = model.score(im)
        for threshold in (.65, .8, .9):
            mask = model.mask(score, threshold)
            baseline = measure_mask(mask).get("aspect_ratio", 0.)
            rows.append(dict(id=row.id, label=row.label, oracle=oracle,
                             threshold=threshold, baseline=baseline,
                             trim_01=central_ratio(mask, .01),
                             trim_025=central_ratio(mask, .025),
                             trim_05=central_ratio(mask, .05),
                             section_ratio=section_ratio(mask)))
        if i % 25 == 0:
            print(i+1, len(calib), flush=True)
    with open("geometry.json", "w") as f:
        json.dump(rows, f, allow_nan=False)


if __name__ == "__main__":
    main()
