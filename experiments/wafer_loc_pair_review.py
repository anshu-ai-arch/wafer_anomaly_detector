"""Additive possible-Loc review for selected frozen baseline decisions."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from specagent.data.wm811k import load_split

PAIR_CLASSES = {"Donut", "Scratch", "Center", "Edge-Loc"}


def evidence(wafer):
    wm = np.asarray(wafer)
    valid, failed = wm > 0, wm == 2
    if not failed.any():
        return {"offset": 0.0, "local_density": 0.0, "ring_fraction": 0.0,
                "line_elongation": 0.0, "score": 0.0}
    coords = np.argwhere(valid)
    center = (coords.min(0) + coords.max(0)) / 2
    scale = np.maximum((coords.max(0) - coords.min(0)) / 2, 1)
    density = ndimage.gaussian_filter(failed.astype(float), 2)
    support = ndimage.gaussian_filter(valid.astype(float), 2)
    density = np.divide(density, support, out=np.zeros_like(density), where=support > .1)
    peak = np.unravel_index(np.argmax(density), density.shape)
    offset = float(np.linalg.norm((np.array(peak) - center) / scale))
    radius = np.linalg.norm((np.indices(wm.shape).transpose(1, 2, 0) - center) / scale, axis=2)
    ring_fraction = float(np.mean(radius[failed] > .55))
    labels, count = ndimage.label(failed, np.ones((3, 3)))
    biggest = np.argwhere(labels == np.argmax(np.bincount(labels[failed], minlength=count + 1)[1:]) + 1)
    covariance = np.cov(biggest.T) if len(biggest) > 2 else np.eye(2)
    eig = np.linalg.eigvalsh(covariance)
    elongation = float(1 - np.sqrt(max(eig[0], 0) / max(eig[1], 1e-8)))
    score = offset * float(density[peak]) * (1 - .5 * ring_fraction) * (1 - .5 * elongation)
    return {"offset": offset, "local_density": float(density[peak]),
            "ring_fraction": ring_fraction, "line_elongation": elongation, "score": score}


def main():
    paths = list(Path('/kaggle/input').rglob('wafer_loc_stress_cases.jsonl'))
    if len(paths) != 1:
        raise ValueError('attach exactly one frozen baseline output')
    baseline = {(case['cohort'], case['image']): case for line in paths[0].open()
                if (case := json.loads(line))['cohort'] in ('calib', 'historical')}
    data = load_split()
    cohorts = {'calib': data[data.split == 'calib'], 'historical': data[data.split == 'test']}
    candidates = {}
    for name, frame in cohorts.items():
        for row in frame.itertuples():
            case = baseline[name, str(row.row)]
            if case['predicted_classes'][0] in PAIR_CLASSES and case['route'] == 'accepted_by_pipeline':
                candidates[name, str(row.row)] = (row.label, evidence(row.waferMap))
    calibration = list(candidates.items())
    options = sorted({features['score'] for (cohort, _), (_, features) in calibration if cohort == 'calib'})
    feasible = []
    for cutoff in options:
        chosen = [(truth, features) for (cohort, _), (truth, features) in calibration
                  if cohort == 'calib' and features['score'] >= cutoff]
        hits = sum(truth == 'Loc' for truth, _ in chosen)
        if hits >= 3 and hits / len(chosen) >= .5:
            feasible.append((hits, -len(chosen), cutoff))
    cutoff = max(feasible)[2] if feasible else None
    report = {'cutoff': cutoff, 'calibration_candidates': sum(key[0] == 'calib' for key in candidates),
              'cohorts': {}}
    with Path('wafer_loc_pair_cases.jsonl').open('w') as output:
        for name, frame in cohorts.items():
            counts = {'total': len(frame), 'extra_review': 0, 'true_loc_flagged': 0,
                      'false_flags': 0, 'accepted_before': 0, 'accepted_after': 0,
                      'correct_accepted_before': 0, 'correct_accepted_after': 0}
            by_class = {}
            for row in frame.itertuples():
                case = baseline[name, str(row.row)]
                old_route = case['route']
                label = case['predicted_classes'][0]
                truth = row.label
                item = candidates.get((name, str(row.row)))
                flag = cutoff is not None and item is not None and item[1]['score'] >= cutoff
                new_route = 'review' if flag else old_route
                counts['extra_review'] += flag
                counts['true_loc_flagged'] += flag and truth == 'Loc'
                counts['false_flags'] += flag and truth != 'Loc'
                counts['accepted_before'] += old_route == 'accepted_by_pipeline'
                counts['accepted_after'] += new_route == 'accepted_by_pipeline'
                counts['correct_accepted_before'] += old_route == 'accepted_by_pipeline' and label == truth
                counts['correct_accepted_after'] += new_route == 'accepted_by_pipeline' and label == truth
                category = by_class.setdefault(truth, {'total': 0, 'before_review': 0,
                                                       'after_review': 0, 'correct_label': 0})
                category['total'] += 1
                category['before_review'] += old_route == 'review'
                category['after_review'] += new_route == 'review'
                category['correct_label'] += label == truth
                output.write(json.dumps({'image': str(row.row), 'cohort': name, 'truth': truth,
                                         'original_label': label, 'original_route': old_route,
                                         'route': new_route, 'rescue_flag': bool(flag),
                                         'loc_score': item[1]['score'] if item else None,
                                         'evidence': item[1] if item else None}) + '\n')
            report['cohorts'][name] = {**counts, 'by_class': by_class}
    Path('wafer_loc_pair_eval.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
