"""Calibration-only Loc rescue with frozen saved baseline case records."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from specagent.data.wm811k import load_split
from specagent.wafer_geometry import wafer_features


def main():
    files = list(Path('/kaggle/input').rglob('wafer_loc_stress_cases.jsonl'))
    if len(files) != 1:
        raise ValueError('attach exactly one frozen baseline output')
    saved = {}
    for line in files[0].open():
        case = json.loads(line)
        if case['cohort'] in ('calib', 'historical'):
            saved[case['cohort'], case['image']] = case
    data = load_split()
    calib = data[data.split == 'calib'].copy()
    test = data[data.split == 'test'].copy()
    if len(calib) != 825 or len(test) != 1614:
        raise ValueError('fixed split changed')
    start = perf_counter()
    calib['features'] = calib.waferMap.map(lambda w: wafer_features(w, local_clusters=True))
    test['features'] = test.waferMap.map(lambda w: wafer_features(w, local_clusters=True))
    feature_ms = 1000 * (perf_counter() - start) / (len(calib) + len(test))
    eligible_calib = calib[calib.row.astype(str).map(lambda i: saved['calib', i]['predicted_classes'] == ['none'])]
    eligible_test = test[test.row.astype(str).map(lambda i: saved['historical', i]['predicted_classes'] == ['none'])]
    y = (eligible_calib.label == 'Loc').to_numpy()
    x = np.stack(eligible_calib.features)
    if y.sum() < 5:
        raise ValueError(f'calibration has only {y.sum()} eligible Loc positives')
    oof = np.zeros(len(y))
    folds = StratifiedKFold(5, shuffle=True, random_state=17)
    for train, validation in folds.split(x, y):
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, random_state=0)
        model.fit(x[train], y[train])
        oof[validation] = model.predict_proba(x[validation])[:, 1]
    budgets = (.01, .02, .05)
    threshold_by_budget = {}
    none = (eligible_calib.label == 'none').to_numpy()
    for budget in budgets:
        options = [float(t) for t in np.unique(oof) if np.mean(oof[none] >= t) <= budget]
        threshold_by_budget[str(budget)] = min(options, default=1.0)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, random_state=0)
    model.fit(x, y)
    inference_start = perf_counter()
    scores = model.predict_proba(np.stack(eligible_test.features))[:, 1]
    infer_ms = 1000 * (perf_counter() - inference_start) / len(test)
    rows = []
    for row, score in zip(eligible_test.itertuples(), scores):
        rows.append((int(row.row), row.label, float(score)))
    report = {'fallback': 'calibration-only 5-fold OOF', 'calib_eligible': len(eligible_calib),
              'calib_loc_positives': int(y.sum()), 'test_eligible': len(eligible_test),
              'feature_ms_per_wafer': feature_ms, 'inference_ms_per_wafer': infer_ms,
              'thresholds': threshold_by_budget, 'budgets': {}}
    for budget, threshold in threshold_by_budget.items():
        flagged = [(i, truth) for i, truth, score in rows if score >= threshold]
        report['budgets'][budget] = {'threshold': threshold, 'flags': len(flagged),
                                     'loc_recovered': sum(t == 'Loc' for _, t in flagged),
                                     'false_none': sum(t == 'none' for _, t in flagged),
                                     'false_random': sum(t == 'Random' for _, t in flagged)}
    Path('wafer_loc_rescue_fallback.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
