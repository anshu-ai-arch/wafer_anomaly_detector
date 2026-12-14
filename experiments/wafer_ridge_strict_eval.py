"""Evaluate geometry+ridge WM-811K scores with the frozen strict policy."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from experiments.wafer_fusion_eval import fit_model
from experiments.wafer_loc_eval import route, score
from specagent.data.wm811k import CLASSES, load_split
from specagent.wafer_geometry import wafer_features
from specagent.wafer_scratch import scratch_ridge_features

POLICY={"Center":.5066666666666667,"Donut":None,"Edge-Loc":.5333333333333333,
"Edge-Ring":.27,"Loc":.54,"Near-full":None,"Random":None,"Scratch":.6233333333333333,"none":.4166666666666667}

def main():
    data=load_split(); ref,calib,test=(data[data.split==s].copy() for s in ('ref','calib','test'))
    cards=json.loads((Path(__file__).parents[1]/'definitions/wm811k/cards.json').read_text())['cards']
    matrices={}
    with threadpool_limits(limits=2):
        for frame in (ref,calib,test):
            base=[wafer_features(w,local_clusters=True) for w in frame.waferMap]
            ridge=[scratch_ridge_features(w) for w in frame.waferMap]
            frame['features']=[np.r_[a,b] for a,b in zip(base,ridge)]
        model=fit_model(ref,calib)
        for frame in (calib,test):
            matrices.update({str(i):dict(zip(model.classes_,p)) for i,p in zip(frame.row,model.predict_proba(np.stack(frame.features)))})
    results={}
    for name,frame in (('calibration',calib),('test',test)):
        cases=route(frame,matrices,POLICY,{},0.0,cards)
        m=score(cases,frame)
        m['class_report']=classification_report(frame.label,[c['predicted_classes'][0] for c in cases],labels=CLASSES,output_dict=True,zero_division=0)
        m['confusion']=confusion_matrix(frame.label,[c['predicted_classes'][0] for c in cases],labels=CLASSES).tolist()
        m['macro_f1']=f1_score(frame.label,[c['predicted_classes'][0] for c in cases],labels=CLASSES,average='macro')
        results[name]=m
        if name=='test':
            Path('wafer_ridge_strict_cases.jsonl').write_text('\n'.join(json.dumps({'cohort':'test',**c}) for c in cases)+'\n')
    report={'policy':POLICY,'feature':'geometry_plus_ridge','arms':results}
    Path('wafer_ridge_strict_eval.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__': main()
