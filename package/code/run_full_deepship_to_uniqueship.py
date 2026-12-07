"""Train on all 609 DeepShip recordings, score the fixed UniqueShip test folds."""
import json, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE=Path(__file__).parent
FEATURES=np.load(HERE/'full_deepship_features.npz')
Xtr,ytr=FEATURES['X'],FEATURES['y']
CACHE=HERE/'feature_cache'
CLASSES=['Cargo','Passengership','Tanker','Tug']
LABELS={x.lower():i for i,x in enumerate(CLASSES)}
OUT=HERE/'full_deepship_to_uniqueship_results.json'
MODELS={
 'Random Forest':RandomForestClassifier(n_estimators=500,class_weight='balanced_subsample',random_state=42,n_jobs=-1),
 'Extra Trees':ExtraTreesClassifier(n_estimators=500,class_weight='balanced',random_state=42,n_jobs=-1),
 'Scaled RBF-SVM':make_pipeline(StandardScaler(),SVC(C=1.0,kernel='rbf',class_weight='balanced',random_state=42)),
 'Scaled Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42)),
}
def metric(y,p):
 return {'accuracy_pct':round(100*accuracy_score(y,p),4),'macro_f1_pct':round(100*f1_score(y,p,labels=range(4),average='macro',zero_division=0),4),'confusion_matrix':confusion_matrix(y,p,labels=range(4)).tolist(),'classification_report':classification_report(y,p,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0)}
def main():
 result={'experiment':'Full DeepShip to UniqueShip external evaluation','training':'All 609 uploaded DeepShip recordings, up to 10 deterministic five-second crops per WAV; no UniqueShip train data or labels used. Models/parameters fixed before test evaluation.','evaluation':'Five predefined vessel-grouped UniqueShip test folds; four shared classes; labels used only for final scoring.','class_order':CLASSES,'training_segments':int(len(ytr)),'models':{},'folds':{},'started_unix':time.time()}
 for name,model in MODELS.items(): model.fit(Xtr,ytr); result['models'][name]={'fold_metrics':{},'oof_y':[],'oof_pred':[]}
 for fold in range(1,6):
  z=np.load(CACHE/f'fold_{fold}_test.npz'); X,y=z['X'],z['y']
  result['folds'][str(fold)]={'n':int(len(y)),'label_counts':{CLASSES[i]:int((y==i).sum()) for i in range(4)}}
  for name,model in MODELS.items():
   p=model.predict(X); result['models'][name]['fold_metrics'][str(fold)]=metric(y,p);result['models'][name]['oof_y'].extend(y.tolist());result['models'][name]['oof_pred'].extend(p.tolist())
  OUT.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(f'fold {fold}/5 done',flush=True)
 for d in result['models'].values(): d['pooled_metrics']=metric(d.pop('oof_y'),d.pop('oof_pred'))
 result['finished_unix']=time.time();OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({k:{'accuracy':v['pooled_metrics']['accuracy_pct'],'macro_f1':v['pooled_metrics']['macro_f1_pct']} for k,v in result['models'].items()},indent=2))
if __name__=='__main__':main()
