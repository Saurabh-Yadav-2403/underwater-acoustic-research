"""Full DeepShip recording-disjoint experiments on the user-provided Kaggle mirror.

Creates deterministic, evenly-spaced five-second segments (maximum 10 per source
recording), extracts the established 334 pooled acoustic features, and evaluates
models with recording-grouped stratified CV. Metrics are reported per segment and
after averaging predicted probabilities per source recording.
"""
import json, time
from pathlib import Path
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent / 'kaggle_deepship'
OUT = Path(__file__).parent / 'full_deepship_cv_results.json'
CACHE = Path(__file__).parent / 'full_deepship_features.npz'
CLASSES = ['Cargo', 'Passenger', 'Tanker', 'Tug']
LABELS = {x: i for i, x in enumerate(CLASSES)}
SEED, FOLDS, MAX_SEGMENTS = 42, 5, 10
SR, DURATION = 22050, 5.0

def feature(y):
    target = int(SR * DURATION)
    if len(y) < target: y = np.pad(y, (0, target-len(y)))
    else: y = y[:target]
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=2048, hop_length=512)
    mfcc = np.vstack([mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2)])
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, n_fft=2048, hop_length=512)
    mel = librosa.power_to_db(mel, ref=np.max)
    return np.concatenate([z for m in (mfcc, mel) for z in (m.mean(axis=1), m.std(axis=1))]).astype(np.float32)

def load_features():
    if CACHE.exists():
        z=np.load(CACHE,allow_pickle=False)
        return z['X'], z['y'], z['groups'], z['recording_names']
    xs=[]; ys=[]; groups=[]; names=[]
    records=[]
    for cls in CLASSES:
        records.extend((p, LABELS[cls]) for p in sorted((ROOT/cls).rglob('*.wav')))
    for k,(p,label) in enumerate(records,1):
        y,_=librosa.load(str(p),sr=SR,mono=True)
        total=len(y); nseg=min(MAX_SEGMENTS,max(1,total//int(SR*DURATION)))
        if nseg == 1: starts=[max(0,(total-int(SR*DURATION))//2)]
        else: starts=np.linspace(0,max(0,total-int(SR*DURATION)),nseg).round().astype(int).tolist()
        gid=p.relative_to(ROOT).as_posix()
        for start in starts:
            xs.append(feature(y[start:start+int(SR*DURATION)]));ys.append(label);groups.append(gid);names.append(gid)
        if k%25==0: print(f'features: {k}/{len(records)} recordings',flush=True)
    X=np.stack(xs); y=np.asarray(ys,dtype=np.int64); groups=np.asarray(groups); names=np.asarray(names)
    np.savez_compressed(CACHE,X=X,y=y,groups=groups,recording_names=names)
    return X,y,groups,names

def metrics(y,pred,labels):
    return {'accuracy_pct':round(100*accuracy_score(y,pred),4),
      'macro_f1_pct':round(100*f1_score(y,pred,labels=range(len(CLASSES)),average='macro',zero_division=0),4),
      'confusion_matrix':confusion_matrix(y,pred,labels=range(len(CLASSES))).tolist(),
      'classification_report':classification_report(y,pred,labels=range(len(CLASSES)),target_names=CLASSES,output_dict=True,zero_division=0)}

def main():
    started=time.time(); X,y,groups,names=load_features()
    cv=StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED)
    models={
      'Random Forest':RandomForestClassifier(n_estimators=500,min_samples_leaf=1,class_weight='balanced_subsample',random_state=SEED,n_jobs=-1),
      'Extra Trees':ExtraTreesClassifier(n_estimators=500,min_samples_leaf=1,class_weight='balanced',random_state=SEED,n_jobs=-1),
      'Scaled RBF-SVM':make_pipeline(StandardScaler(),SVC(C=1.0,kernel='rbf',class_weight='balanced',probability=True,random_state=SEED)),
      'Scaled Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',random_state=SEED)),
    }
    result={'experiment':'Full DeepShip recording-disjoint five-fold CV','source':'User-uploaded archive matching Kaggle deku14all1/deepship v1 manifest; license listed Unknown',
      'seed':SEED,'folds':FOLDS,'classes':CLASSES,'recordings':int(len(np.unique(groups))),
      'segments':int(len(y)),'segments_per_recording_max':MAX_SEGMENTS,
      'feature_recipe':'Mono 22050 Hz, evenly spaced non-overlapping 5-second crops (up to 10/recording); pooled mean/std of 39 MFCC+delta+delta2 and 128 log-mel bands (334 features).',
      'split':'StratifiedGroupKFold grouped by source recording path; all segments from one WAV remain in one fold. Vessel IDs are incomplete, especially Tanker and Tug; this is recording-disjoint, not vessel-disjoint.',
      'models':{},'fold_assignments':{},'started_unix':started}
    for fold,(tr,te) in enumerate(cv.split(X,y,groups),1):
      result['fold_assignments'][str(fold)]={'train_recordings':int(len(np.unique(groups[tr]))),'test_recordings':int(len(np.unique(groups[te]))),'test_segments':int(len(te)),'test_recordings_by_class':{CLASSES[c]:int(len(set(groups[te][y[te]==c]))) for c in range(len(CLASSES))}}
      unique_test=np.unique(groups[te])
      for name,proto in models.items():
        model=proto
        model.fit(X[tr],y[tr]); pred=model.predict(X[te])
        if hasattr(model,'predict_proba'): proba=model.predict_proba(X[te]); class_order=model.classes_
        else: continue
        if name not in result['models']: result['models'][name]={'folds':{},'oof_y':[],'oof_pred':[],'record_y':[],'record_pred':[]}
        idx={int(c):j for j,c in enumerate(class_order)}
        for gid in unique_test:
          ix=np.flatnonzero(groups[te]==gid); true=int(y[te][ix[0]])
          avg=np.mean(proba[ix],axis=0); pred_record=int(class_order[np.argmax(avg)])
          result['models'][name]['record_y'].append(true);result['models'][name]['record_pred'].append(pred_record)
        result['models'][name]['oof_y'].extend(y[te].tolist());result['models'][name]['oof_pred'].extend(pred.tolist())
        result['models'][name]['folds'][str(fold)]={'segment':metrics(y[te],pred,CLASSES),'recording':metrics([y[te][np.flatnonzero(groups[te]==g)[0]] for g in unique_test],[int(class_order[np.argmax(np.mean(proba[np.flatnonzero(groups[te]==g)],axis=0))]) for g in unique_test],CLASSES)}
      print(f'fold {fold}/{FOLDS} done',flush=True)
      OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for name,d in result['models'].items():
      d['overall_oof_segment_metrics']=metrics(d.pop('oof_y'),d.pop('oof_pred'),CLASSES)
      d['overall_oof_recording_metrics']=metrics(d.pop('record_y'),d.pop('record_pred'),CLASSES)
    result['finished_unix']=time.time();result['elapsed_seconds']=round(time.time()-started,2)
    OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:{'segment':v['overall_oof_segment_metrics']['accuracy_pct'],'segment_macro_f1':v['overall_oof_segment_metrics']['macro_f1_pct'],'recording':v['overall_oof_recording_metrics']['accuracy_pct'],'recording_macro_f1':v['overall_oof_recording_metrics']['macro_f1_pct']} for k,v in result['models'].items()},indent=2),flush=True)

if __name__=='__main__':main()
