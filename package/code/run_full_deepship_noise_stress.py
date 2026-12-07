"""Full DeepShip recording-grouped corruption stress test for clean-trained baselines."""
import json,time
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE=Path(__file__).parent; ROOT=HERE/'kaggle_deepship'
Z=np.load(HERE/'full_deepship_features.npz'); X,y,groups=Z['X'],Z['y'],Z['groups']
CLASSES=['Cargo','Passenger','Tanker','Tug']; SR=22050; DUR=5; N=int(SR*DUR); SEED=20261206
CONDS=[('gaussian_snr_0dB','gaussian',0),('gaussian_snr_10dB','gaussian',10),('gaussian_snr_20dB','gaussian',20),('impulse_density_0.05','impulse',.05)]
REPEATS=3; OUT=HERE/'full_deepship_noise_stress_results.json'

def feature(a):
 if len(a)<N:a=np.pad(a,(0,N-len(a)))
 else:a=a[:N]
 m=librosa.feature.mfcc(y=a,sr=SR,n_mfcc=13,n_fft=2048,hop_length=512);m=np.vstack([m,librosa.feature.delta(m),librosa.feature.delta(m,order=2)])
 mel=librosa.feature.melspectrogram(y=a,sr=SR,n_mels=128,n_fft=2048,hop_length=512);mel=librosa.power_to_db(mel,ref=np.max)
 return np.concatenate([q for x0 in (m,mel) for q in (x0.mean(1),x0.std(1))]).astype(np.float32)
def scores(yt,yp):
 return {'accuracy_pct':round(100*accuracy_score(yt,yp),4),'macro_f1_pct':round(100*f1_score(yt,yp,labels=range(4),average='macro',zero_division=0),4),
  'confusion_matrix':confusion_matrix(yt,yp,labels=range(4)).tolist(),'classification_report':classification_report(yt,yp,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0)}
def corrupt(a,kind,val,seed):
 rng=np.random.default_rng(seed);a=a.astype(np.float32,copy=True)
 if kind=='gaussian':
  p=float(np.mean(a*a));pn=p/(10**(val/10));a += rng.normal(0,np.sqrt(pn),size=a.shape).astype(np.float32)
 else:
  count=max(1,int(len(a)*val));idx=rng.choice(len(a),size=count,replace=False);a[idx]=rng.uniform(-1,1,size=count)
 return np.clip(a,-1,1)
def record_scores(model, rows):
 yt=[];yp=[]
 for ys,ps in rows:
  yt.append(ys);ps=np.asarray(ps)
  yp.append(int(ps.mean(axis=0).argmax()))
 return scores(np.asarray(yt),np.asarray(yp))

def main():
 t0=time.time();cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
 models={
  'Scaled RBF-SVM':lambda:make_pipeline(StandardScaler(),SVC(C=1.0,kernel='rbf',class_weight='balanced',probability=True,random_state=42)),
  'Scaled Logistic Regression':lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42)),
  'Random Forest':lambda:RandomForestClassifier(n_estimators=500,class_weight='balanced_subsample',random_state=42,n_jobs=-1),
 }
 result={'experiment':'Full DeepShip grouped-CV clean-trained noise stress test','recordings':int(len(np.unique(groups))),'segments':int(len(y)),'folds':5,'repeats_per_corruption':REPEATS,
  'conditions':{n:{'type':k,'setting':v} for n,k,v in CONDS},'training':'Each model is fitted on clean training-fold segments only. All segments from a WAV remain in one fold.','evaluation_unit':'One fixed center five-second crop and one prediction per held-out WAV; 609 recording units.','test_crops':609,'crop_policy':'Central five-second crop, independently perturbed for each corruption draw.',
  'noise':'Gaussian white noise calibrated to each segment mean-square power at 0, 10, and 20 dB SNR; impulse noise replaces 5% of samples with uniform[-1,1]. Deterministic independent perturbation seeds per recording, segment, condition, and repeat.',
  'models':{},'started_unix':t0}
 folds=list(cv.split(X,y,groups))
 clean_rows={n:{'y':[],'p':[]} for n in models}
 corrupt_rows={n:{c:[{'y':[],'p':[]} for _ in range(REPEATS)] for c,_,_ in CONDS} for n in models}
 for fold,(tr,te) in enumerate(folds,1):
  fitted={n:make().fit(X[tr],y[tr]) for n,make in models.items()}
  test_groups=np.unique(groups[te])
  fold_y=[];fold_clean=[];fold_noise={c:[[] for _ in range(REPEATS)] for c,_,_ in CONDS}
  for gi,g in enumerate(test_groups,1):
   loc=np.flatnonzero(groups[te]==g); true=int(y[te][loc[0]])
   path=ROOT/g;info=sf.info(str(path));seg_orig=5*info.samplerate
   center=max(0,(info.frames-seg_orig)//2)
   clean_wave,_=librosa.load(str(path),sr=SR,mono=True,offset=center/info.samplerate,duration=5.0)
   fold_y.append(true);fold_clean.append(feature(clean_wave))
   token=sum((i+1)*ord(ch) for i,ch in enumerate(g))
   for cname,kind,val in CONDS:
    for repeat in range(REPEATS):
     seed=SEED+fold*1000003+repeat*1009+token*17+int(val*100 if isinstance(val,float) else val)
     fold_noise[cname][repeat].append(feature(corrupt(clean_wave,kind,val,seed)))
   if gi%100==0:print(f'fold {fold}: corrupted {gi}/{len(test_groups)} recordings once for all models',flush=True)
  clean_arr=np.stack(fold_clean)
  for name,model in fitted.items():
   clean_pred=model.predict_proba(clean_arr).argmax(1);clean_rows[name]['y'].extend(fold_y);clean_rows[name]['p'].extend(clean_pred.tolist())
   for cname,_,_ in CONDS:
    for repeat in range(REPEATS):
     p=model.predict_proba(np.stack(fold_noise[cname][repeat])).argmax(1);r=corrupt_rows[name][cname][repeat];r['y'].extend(fold_y);r['p'].extend(p.tolist())
  print(f'fold {fold}/5 complete',flush=True)
 for name in models:
  result['models'][name]={'clean':scores(np.asarray(clean_rows[name]['y']),np.asarray(clean_rows[name]['p'])),'conditions':{}}
  for cname,_,_ in CONDS:
   reps=[scores(np.asarray(r['y']),np.asarray(r['p'])) for r in corrupt_rows[name][cname]]
   result['models'][name]['conditions'][cname]={'repeat_metrics':reps,
    'accuracy_mean_pct':round(float(np.mean([x['accuracy_pct'] for x in reps])),4),'accuracy_sd_pct':round(float(np.std([x['accuracy_pct'] for x in reps],ddof=1)),4),
    'macro_f1_mean_pct':round(float(np.mean([x['macro_f1_pct'] for x in reps])),4),'macro_f1_sd_pct':round(float(np.std([x['macro_f1_pct'] for x in reps],ddof=1)),4)}
 OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
 result['elapsed_seconds']=round(time.time()-t0,2);result['finished_unix']=time.time();OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({m:{'clean':d['clean']['accuracy_pct'],'noise':{c:(x['accuracy_mean_pct'],x['macro_f1_mean_pct']) for c,x in d['conditions'].items()}} for m,d in result['models'].items()},indent=2),flush=True)

if __name__=='__main__':main()
