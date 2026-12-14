"""CPU-only ref-mask-trained candidate; fixed calibration selection then one test.
Only numerical results leave Kaggle. No model weights or images are exported.
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from specagent.datasets import CarinthiaS
from specagent.segmentation import PixelSegmenter
from specagent.measure import measure_mask


def main():
    ds = CarinthiaS()
    ref = ds.items[ds.items.split == 'ref'].groupby('label', group_keys=False).apply(
        lambda g: g.sample(min(40, len(g)), random_state=42)).reset_index(drop=True)
    def pair(i):
        im = ds.m.open_image(ds._paths[i])
        gt = np.asarray(Image.open(ds._masks[i]).convert('L'))[:, :im.width] > 0
        return im, gt
    model = PixelSegmenter().fit(pair(i) for i in ref.id)
    print('Fitted only reference masks:', ref.groupby('label').size().to_dict(), flush=True)
    thresholds = [.35, .5, .65, .8]
    rows = []
    def evaluate(split, thresholds):
        items = ds.items[ds.items.split == split]
        for j, item in enumerate(items.itertuples(index=False)):
            im, gt = pair(item.id)
            t = time.perf_counter()
            score = model.score(im)
            elapsed = time.perf_counter()-t
            oracle = measure_mask(gt)
            for threshold in thresholds:
                mask = model.mask(score, threshold)
                m = measure_mask(mask)
                union = (mask|gt).sum()
                rows.append(dict(id=item.id, label=item.label, split=split, threshold=threshold,
                    iou=float((mask&gt).sum()/union) if union else 1., found=m['found'],
                    aspect=m.get('aspect_ratio', 0.), oracle_aspect=oracle.get('aspect_ratio', 0.),
                    seconds=elapsed))
            if j % 25 == 0:
                pd.DataFrame(rows).to_csv('measurements.csv', index=False)
                print(split, j+1, '/', len(items), flush=True)
    evaluate('calib', thresholds)
    cal = pd.DataFrame(rows)
    candidates = []
    for threshold, g in cal.groupby('threshold'):
        clean = g[g.label == 'No visible defect']
        defect = g[g.label != 'No visible defect']
        scratch = g[g.label == 'Scratch']
        candidates.append(dict(threshold=float(threshold), clean_fpr=float(clean.found.mean()),
            macro_iou=float(defect.groupby('label').iou.median().mean()),
            scratch_iou=float(scratch.iou.median())))
    # Selection rule fixed before results: prefer <=5% clean false alarms,
    # then highest class-balanced overlap. If none qualify, minimum false alarm.
    acceptable = [c for c in candidates if c['clean_fpr'] <= .05]
    chosen = max(acceptable, key=lambda c: c['macro_iou']) if acceptable else min(
        candidates, key=lambda c: (c['clean_fpr'], -c['macro_iou']))
    manifest = dict(supervised=True, reference_ids=ref.id.tolist(), candidates=candidates,
        selected=chosen, test_used_for_selection=False, auto_rules_enabled=False)
    Path('selection.json').write_text(json.dumps(manifest, indent=2))
    print('Frozen selection:', chosen, flush=True)
    evaluate('test', [chosen['threshold']])
    df = pd.DataFrame(rows)
    df.to_csv('measurements.csv', index=False)
    summary=[]
    for (split, threshold, label), g in df.groupby(['split','threshold','label']):
        summary.append(dict(split=split, threshold=float(threshold), label=label, n=len(g),
            found_rate=float(g.found.mean()), median_iou=float(g.iou.median()),
            aspect_over_5_rate=float((g.aspect>5).mean()),
            oracle_aspect_over_5_rate=float((g.oracle_aspect>5).mean()),
            median_seconds=float(g.seconds.median())))
    Path('summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
