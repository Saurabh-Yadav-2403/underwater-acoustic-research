"""Compact log-mel CNN and fold-specific DANN on full DeepShip/UniqueShip."""
import copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report

HERE=Path(__file__).parent
CLASSES=['Cargo','Passenger','Tanker','Tug']; TARGET_CLASSES=['Cargo','Passengership','Tanker','Tug']
OUT=HERE/'cnn_dann_results.json'
SEED=42; BATCH=64; MAX_EPOCHS=12; PATIENCE=3; DANN_EPOCHS=8
torch.manual_seed(SEED);np.random.seed(SEED);torch.set_num_threads(4)
DEVICE=torch.device('cpu')

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,alpha): ctx.alpha=alpha; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.alpha*g,None

class AcousticCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
          nn.Conv2d(1,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
          nn.Conv2d(16,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
          nn.Conv2d(32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),
          nn.Linear(64*16,128),nn.ReLU(),nn.Dropout(.25))
        self.classifier=nn.Linear(128,4)
        self.domain=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,2))
    def forward(self,x,alpha=0.0):
        h=self.encoder(x); return self.classifier(h),self.domain(GRL.apply(h,alpha))

def metrics(y,p):
    return {'accuracy_pct':round(100*accuracy_score(y,p),4),'macro_f1_pct':round(100*f1_score(y,p,labels=range(4),average='macro',zero_division=0),4),
      'confusion_matrix':confusion_matrix(y,p,labels=range(4)).tolist(),
      'classification_report':classification_report(y,p,labels=range(4),target_names=TARGET_CLASSES,output_dict=True,zero_division=0)}

def tensors(X):
    t=torch.from_numpy(X[:,None].astype(np.float32,copy=False)).to(DEVICE)
    return F.avg_pool2d(t,kernel_size=2)

def predict(model,X):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),BATCH): out.append(torch.softmax(model(X[i:i+BATCH])[0],dim=1).cpu().numpy())
    return np.concatenate(out)

def fit_supervised(X,y,epochs,validation=None,patience=PATIENCE,init_state=None):
    model=AcousticCNN().to(DEVICE); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    if init_state is not None:model.load_state_dict(init_state)
    counts=np.bincount(y,minlength=4); weights=torch.tensor(len(y)/(4*np.maximum(counts,1)),dtype=torch.float32,device=DEVICE)
    lossfn=nn.CrossEntropyLoss(weight=weights)
    ds=TensorDataset(tensors(X),torch.tensor(y,dtype=torch.long,device=DEVICE)); gen=torch.Generator().manual_seed(SEED)
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True,generator=gen,num_workers=0)
    best=-1; best_epoch=epochs; best_state=None; bad=0; history=[]
    for epoch in range(1,epochs+1):
        model.train(); losses=[]
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); logits,_=model(xb); loss=lossfn(logits,yb);loss.backward();opt.step();losses.append(float(loss.detach()))
        row={'epoch':epoch,'train_loss':float(np.mean(losses))}
        if validation is not None:
            vx,vy=validation; pr=predict(model,tensors(vx)).argmax(1); score=f1_score(vy,pr,average='macro',zero_division=0);row['validation_macro_f1']=float(score)
            if score>best+1e-5:
                best=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());bad=0
            else: bad+=1
        history.append(row)
        print(f'epoch {epoch}/{epochs}: train_loss={row["train_loss"]:.4f}'+(f' val_macro_f1={row["validation_macro_f1"]:.4f}' if 'validation_macro_f1' in row else ''),flush=True)
        if validation is not None and bad>=patience: break
    if best_state is not None:model.load_state_dict(best_state)
    return model,best_epoch,history

def record_agg(prob,groups,y):
    rg=np.unique(groups); ry=[];rp=[]
    for g in rg:
        ix=np.flatnonzero(groups==g);ry.append(int(y[ix[0]]));rp.append(int(np.mean(prob[ix],axis=0).argmax()))
    return np.asarray(ry),np.asarray(rp)

def run_source_cv(source):
    X,y,groups=source['X'],source['y'],source['groups']
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    fold_results={};oof_y=[];oof_pred=[];rec_y=[];rec_pred=[];epochs=[]
    for fold,(tr,te) in enumerate(cv.split(X,y,groups),1):
        inner=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+fold)
        itr,iv=next(inner.split(X[tr],y[tr],groups[tr])); train_idx=tr[itr];val_idx=tr[iv]
        model,best_epoch,hist=fit_supervised(X[train_idx],y[train_idx],MAX_EPOCHS,(X[val_idx],y[val_idx]))
        epochs.append(best_epoch); proba=predict(model,tensors(X[te])); pred=proba.argmax(1)
        r_y,r_p=record_agg(proba,groups[te],y[te]);fold_results[str(fold)]={'segment':metrics(y[te],pred),'recording':metrics(r_y,r_p),'best_epoch':best_epoch,'history':hist,
          'train_recordings':int(len(np.unique(groups[train_idx]))),'validation_recordings':int(len(np.unique(groups[val_idx]))),'test_recordings':int(len(np.unique(groups[te])))}
        oof_y.extend(y[te]);oof_pred.extend(pred);rec_y.extend(r_y);rec_pred.extend(r_p)
        print(f'CNN source CV fold {fold}/5 best epoch={best_epoch}',flush=True)
    return {'folds':fold_results,'pooled_oof_segment':metrics(np.asarray(oof_y),np.asarray(oof_pred)),'pooled_oof_recording':metrics(np.asarray(rec_y),np.asarray(rec_pred)),'selected_epoch_median':int(np.median(epochs)),'selected_epochs':epochs}

def fit_dann(sourceX,sourcey,targetX,init_state,epochs=DANN_EPOCHS):
    model=AcousticCNN().to(DEVICE);model.load_state_dict(init_state); opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
    counts=np.bincount(sourcey,minlength=4);weights=torch.tensor(len(sourcey)/(4*np.maximum(counts,1)),dtype=torch.float32,device=DEVICE)
    classloss=nn.CrossEntropyLoss(weight=weights);domainloss=nn.CrossEntropyLoss()
    sx=tensors(sourceX);tx=tensors(targetX);n_src=len(sourcey);steps=math.ceil(n_src/BATCH)
    for epoch in range(epochs):
        model.train(); order=torch.randperm(len(tx)); src_order=torch.randperm(n_src); pos=0
        for step in range(steps):
            si=src_order[step*BATCH:min((step+1)*BATCH,n_src)]; b=len(si)
            if b==0:continue
            if pos+b>len(order): order=torch.randperm(len(tx));pos=0
            ti=order[pos:pos+b];pos+=b
            xs=sx[si]; xt=tx[ti]; xb=torch.cat((xs,xt)); dom=torch.cat((torch.zeros(b,dtype=torch.long,device=DEVICE),torch.ones(b,dtype=torch.long,device=DEVICE)))
            prog=(epoch*steps+step)/(epochs*steps);alpha=2/(1+math.exp(-10*prog))-1
            opt.zero_grad(set_to_none=True); cls,domain=model(xb,alpha)
            loss=classloss(cls[:b],torch.tensor(sourcey[si.cpu().numpy()],dtype=torch.long,device=DEVICE))+domainloss(domain,dom)
            loss.backward();opt.step()
    return model

def main():
    started=time.time();source=np.load(HERE/'deep_logmel.npz');cv=run_source_cv(source)
    epoch=cv['selected_epoch_median']; fullmodel,_,fullhist=fit_supervised(source['X'],source['y'],epoch)
    base_state=copy.deepcopy(fullmodel.state_dict())
    # Matched source-only control receives the same extra number of source updates
    # that the DANN model receives during adaptation.
    source_control,_,control_hist=fit_supervised(source['X'],source['y'],DANN_EPOCHS,init_state=base_state)
    torch.save(source_control.state_dict(),HERE/'compact_logmel_cnn_source.pt')
    result={'experiment':'Compact CNN and DANN','seed':SEED,'architecture':'3 convolution blocks (16/32/64 channels), 128-dimensional embedding, global 4x4 pooling; 4-class head; separate 2-class domain head; log-mel input (128 bands, five seconds).',
      'input':'Mono 22.05-kHz audio; first/evenly spaced deterministic five-second clips; per-clip log-mel dB normalized/clipped to [-80,0] then scaled to [-1,0].',
      'source_cv':cv,'source_full_training_epochs_to_base':epoch,'source_full_training_history':fullhist,
      'source_only_matched_control_additional_epochs':DANN_EPOCHS,'source_only_matched_control_history':control_hist,
      'source_model_parameters':sum(p.numel() for p in source_control.parameters()),'source_model_state_bytes':(HERE/'compact_logmel_cnn_source.pt').stat().st_size,
      'source_only_external':{},'source_only_matched_control_external':{},'dann_external':{},'adaptation':'Per UniqueShip fold, only the official training split audio was included as unlabeled target domain; target class labels were not loaded by the learner. DANN initialized from the same source-only checkpoint as the matched control and received the same number of additional source updates alongside domain loss and gradient reversal. Held-out test folds were used only for final scoring.',
      'started_unix':started}
    OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    pooled={k:{'y':[],'p':[]} for k in ['source_only_external','source_only_matched_control_external','dann_external']}
    for fold in range(1,6):
        test=np.load(HERE/f'uniqueship_fold_{fold}_test_logmel.npz'); prob=predict(fullmodel,tensors(test['X']));pr=prob.argmax(1)
        result['source_only_external'][str(fold)]={'n':len(pr),'metrics':metrics(test['y'],pr)}
        pooled['source_only_external']['y'].extend(test['y'].tolist());pooled['source_only_external']['p'].extend(pr.tolist())
        cp=predict(source_control,tensors(test['X'])).argmax(1)
        result['source_only_matched_control_external'][str(fold)]={'n':len(cp),'metrics':metrics(test['y'],cp)}
        pooled['source_only_matched_control_external']['y'].extend(test['y'].tolist());pooled['source_only_matched_control_external']['p'].extend(cp.tolist())
        OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(f'source-only CNN external fold {fold}/5',flush=True)
    for fold in range(1,6):
        target=np.load(HERE/f'uniqueship_fold_{fold}_train_unlabeled_logmel.npz')['X'];test=np.load(HERE/f'uniqueship_fold_{fold}_test_logmel.npz')
        model=fit_dann(source['X'],source['y'],target,base_state)
        prob=predict(model,tensors(test['X']));pr=prob.argmax(1)
        result['dann_external'][str(fold)]={'n':len(pr),'target_train_unlabeled_n':len(target),'metrics':metrics(test['y'],pr)}
        pooled['dann_external']['y'].extend(test['y'].tolist());pooled['dann_external']['p'].extend(pr.tolist())
        torch.save(model.state_dict(),HERE/f'compact_dann_fold_{fold}.pt')
        print(f'DANN external fold {fold}/5',flush=True)
        OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for key,d in pooled.items():result[key+'_pooled']=metrics(np.asarray(d['y']),np.asarray(d['p']))
    result['elapsed_seconds']=round(time.time()-started,2);result['finished_unix']=time.time();OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('completed neural experiments',OUT,flush=True)

if __name__=='__main__':main()
