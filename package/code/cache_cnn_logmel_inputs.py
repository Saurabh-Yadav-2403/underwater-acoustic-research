"""Cache normalized log-mel tensors for source, target train and held-out target."""
import csv, io, json, time, random
from pathlib import Path, PurePosixPath
import numpy as np
import librosa
import zipfile

HERE=Path(__file__).parent
DEEP=HERE/'kaggle_deepship'
STAGE=HERE/'stage'/'allclass_5hours'
ARCHIVE=HERE/'allclass_5hours_repacked.zip'
FEATURES=np.load(HERE/'full_deepship_features.npz')
CLASSES=['Cargo','Passenger','Tanker','Tug']
SR=22050; SEG=int(SR*5); HOP=512; FFT=2048; NMELS=128

def logmel(y):
    if len(y)<SEG: y=np.pad(y,(0,SEG-len(y)))
    else: y=y[:SEG]
    mel=librosa.feature.melspectrogram(y=y,sr=SR,n_fft=FFT,hop_length=HOP,n_mels=NMELS)
    db=librosa.power_to_db(mel,ref=np.max)
    return (np.clip(db,-80,0)/80.0).astype(np.float16)

def audio_bytes_to_tensor(buf):
    y,_=librosa.load(io.BytesIO(buf),sr=SR,mono=True,duration=5.0)
    return logmel(y)

def load_csv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def source_cache():
    out=HERE/'deep_logmel.npz'
    if out.exists(): return
    xs=[]; groups=FEATURES['groups']; unique=list(dict.fromkeys(groups.tolist()))
    for n,g in enumerate(unique,1):
        p=DEEP/g; y,_=librosa.load(str(p),sr=SR,mono=True)
        count=int(np.sum(groups==g)); starts=[max(0,(len(y)-SEG)//2)] if count==1 else np.linspace(0,max(0,len(y)-SEG),count).round().astype(int).tolist()
        xs.extend(logmel(y[s:s+SEG]) for s in starts)
        if n%50==0: print(f'source logmel {n}/{len(unique)}',flush=True)
    np.savez_compressed(out,X=np.stack(xs),y=FEATURES['y'],groups=groups)
    print('wrote DeepShip logmel cache',len(xs),flush=True)

def target_test_cache():
    for fold in range(1,6):
        out=HERE/f'uniqueship_fold_{fold}_test_logmel.npz'
        if out.exists(): continue
        rows=[r for r in load_csv(STAGE/f'fold_{fold}'/'metadata_5s_test.csv') if r.get('label','').strip().lower() in {'cargo','passengership','tanker','tug'}]
        xs=[]; ys=[]
        for i,r in enumerate(rows,1):
            p=(STAGE/f'fold_{fold}'/r['path']).resolve()
            xs.append(logmel(librosa.load(str(p),sr=SR,mono=True,duration=5.0)[0]));ys.append({'cargo':0,'passengership':1,'tanker':2,'tug':3}[r['label'].lower()])
            if i%500==0: print(f'test fold {fold}: {i}/{len(rows)}',flush=True)
        np.savez_compressed(out,X=np.stack(xs),y=np.asarray(ys,dtype=np.int64))
        print(f'wrote test logmel fold {fold}: {len(ys)}',flush=True)

def target_train_caches():
    if not ARCHIVE.exists(): raise FileNotFoundError(ARCHIVE)
    with zipfile.ZipFile(ARCHIVE,'r') as zf:
      available=set(zf.namelist())
      for fold in range(1,6):
        out=HERE/f'uniqueship_fold_{fold}_train_unlabeled_logmel.npz'
        if out.exists(): continue
        rows=load_csv(STAGE/f'fold_{fold}'/'metadata_5s_train.csv')
        # Uniformly sample paths without consulting label values so target
        # class membership never influences the adaptation data selection.
        rows=random.Random(4200+fold).sample(rows,min(12000,len(rows)))
        xs=[]; found=0
        for i,r in enumerate(rows,1):
            rel=PurePosixPath('allclass_5hours')/f'fold_{fold}'/PurePosixPath(r['path'])
            member=str(PurePosixPath(*[part for part in rel.parts if part!='..']))
            # The dataset paths are ../audio/...; normalize the fold-relative path.
            member=f'allclass_5hours/audio/{PurePosixPath(r["path"]).name}' if member not in available else member
            if member not in available:
                # Preserve nested path components after the audio directory if present.
                bits=list(PurePosixPath(r['path']).parts)
                if 'audio' in bits:
                    member='allclass_5hours/audio/'+'/'.join(bits[bits.index('audio')+1:])
            if member not in available: raise FileNotFoundError(f'No archive member for {r["path"]}: {member}')
            xs.append(audio_bytes_to_tensor(zf.read(member)));found+=1
            if i%1000==0: print(f'train fold {fold}: {i}/{len(rows)}',flush=True)
        np.savez_compressed(out,X=np.stack(xs))
        print(f'wrote target train fold {fold}: {found} unlabeled inputs (uniform sample of all training labels)',flush=True)

if __name__=='__main__':
    start=time.time();source_cache();target_test_cache();target_train_caches();print(f'finished cache generation in {(time.time()-start)/60:.1f} min',flush=True)
