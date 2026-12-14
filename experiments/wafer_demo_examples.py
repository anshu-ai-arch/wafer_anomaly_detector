"""Export three explicitly selected historical WM-811K demonstration maps."""
import json
from pathlib import Path
from specagent.data.wm811k import load_split

def main():
    source, = Path('/kaggle/input').rglob('wafer_ridge_strict_cases.jsonl')
    cases = [json.loads(s) for s in source.open()]
    frame = load_split()
    test = frame[frame.split == 'test'].set_index('row')
    def choose(truth, predicted=None, review=False):
        eligible = [c for c in cases if test.loc[int(c['image']), 'label'] == truth
                    and (predicted is None or c['predicted_classes'] == [predicted])
                    and (c['route'] == 'review') == review]
        if review:
            return min(eligible, key=lambda c: c['confidence'])
        return max(eligible, key=lambda c: c['confidence'])
    selected = [('clear', choose('Edge-Ring','Edge-Ring')),
                ('scratch', choose('Scratch','Scratch')),
                ('loc', choose('Loc', review=True))]
    out = []
    for key, case in selected:
        row = test.loc[int(case['image'])]
        record = {'id':key,'source':'WM-811K','row_id':case['image'],'lot':str(row.lot),
                  'truth':row.label,'selection':'curated historical illustration, not fresh validation',
                  'expected_label':case['predicted_classes'][0], 'expected_score':case['confidence'],
                  'expected_route':case['route'],'map':row.waferMap.tolist()}
        out.append(record)
    Path('demo_examples.json').write_text(json.dumps(out))
    print(json.dumps([{k:v for k,v in r.items() if k!='map'} for r in out]),flush=True)
if __name__=='__main__': main()

