"""
Created on Mon Nov  2 14:14:43 2026

@author: Lenovo
"""

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, json, time, platform, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261102
NUM = ['Age', 'SibSp', 'Parch', 'Fare']
CAT = {'Pclass': ['1', '2', '3'], 'Sex': ['female', 'male'], 'Embarked': ['C', 'Q', 'S']}

def clean(raw):
    d = raw.copy()
    d['Pclass'] = d.Pclass.astype('string').str.strip().str.lower().replace(
        {'first':'1', 'second':'2', 'third':'3'})
    d['Sex'] = d.Sex.astype('string').str.strip().str.lower().replace(
        {'m':'male', 'man':'male', 'f':'female', 'woman':'female'})
    d['Embarked'] = d.Embarked.astype('string').str.strip().str.upper().replace(
        {'SOUTHAMPTON':'S', 'CHERBOURG':'C', 'QUEENSTOWN':'Q'})
    bad = {}
    for c, valid in CAT.items():
        mask = d[c].notna() & ~d[c].isin(valid)
        bad[c] = int(mask.sum())
        d.loc[mask,c] = pd.NA
    for c, lo, hi in [('Age',0,100),('SibSp',0,10),('Parch',0,10),('Fare',0,1000)]:
        n = pd.to_numeric(d[c], errors='coerce')
        mask = n.notna() & (~n.between(lo,hi) | ((n % 1 != 0) if c in ['SibSp','Parch'] else False))
        bad[c] = int(mask.sum())
        d[c] = n.mask(mask)

    d['HasCabin'] = (d.Cabin.notna() & d.Cabin.astype('string').str.strip().ne('')).astype(int)
    return d, bad

def prepare(train, test):
    a, ba = clean(train); b, bb = clean(test)
    fill = {c:float(a[c].median()) for c in NUM}
    fill.update({c:str(a[c].mode().iloc[0]) for c in CAT})
    audit=[]
    for name, raw, d, bad in [('train',train,a,ba),('test',test,b,bb)]:
        for c in raw:
            if c == 'Survived': continue
            audit.append(dict(split=name,column=c,missing_before=int(raw[c].isna().sum()),
                missing_clean=int(d[c].isna().sum()),bad=bad.get(c,0),
                unique_before=int(raw[c].nunique()),unique_after=int(d[c].nunique())))
        for c,v in fill.items(): d[c]=d[c].fillna(v)
    mean=a[NUM].mean(); sd=a[NUM].std(ddof=0).replace(0,1)
    names=NUM+['HasCabin']+[c+'_'+v for c,vs in CAT.items() for v in vs]
    def encode(d):
        return np.column_stack([(d[NUM]-mean)/sd,d.HasCabin.to_numpy(),
            *[(d[c]==v).astype(float).to_numpy() for c,vs in CAT.items() for v in vs]]).astype(float)
    return encode(a),encode(b),audit,fill,names,mean.to_dict(),sd.to_dict(),a,b

def knn(x, y, t, k):
    dist=((t[:,None,:]-x[None,:,:])**2).sum(axis=2)
    idx=np.argsort(dist,axis=1,kind='stable')[:,:k]
    return (y[idx].sum(axis=1)>k/2).astype(int)

def sigmoid(z):
    return np.exp(-np.logaddexp(0,-z))

def ann(x,y,t,lr,epochs=3000):
    rng=np.random.default_rng(SEED)
    w1=rng.normal(0,np.sqrt(2/x.shape[1]),(x.shape[1],16)); b1=np.zeros(16)
    w2=rng.normal(0,np.sqrt(1/16),(16,1)); b2=np.zeros(1)
    yy=y[:,None]; losses=[]
    for _ in range(epochs):
        z1=x@w1+b1; h=np.maximum(z1,0); z=h@w2+b2
        losses.append(float(np.mean(np.logaddexp(0,z)-yy*z)))
        dz=(sigmoid(z)-yy)/len(x)
        dw2=h.T@dz; db2=dz.sum(axis=0)
        dh=(dz@w2.T)*(z1>0)
        dw1=x.T@dh; db1=dh.sum(axis=0)
        w1-=lr*dw1; b1-=lr*db1; w2-=lr*dw2; b2-=lr*db2
    def prob(v): return sigmoid(np.maximum(v@w1+b1,0)@w2+b2).ravel()
    return (prob(t)>=.5).astype(int),losses,float(np.mean((prob(x)>=.5)==y))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',default='D:/浏览器下载'); ap.add_argument('--out',default='results')
    args=ap.parse_args(); root=Path(args.data_dir); out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    files=['titanic_student_train_polluted.csv','titanic_student_test_polluted.csv','titanic_teacher_test_ground_truth.csv']
    train,test,truth=[pd.read_csv(root/f) for f in files]
    assert len(test)==len(truth) and truth.Survived.isin([0,1]).all()
    y=train.Survived.to_numpy(int); target=truth.Survived.to_numpy(int)
    x,t,audit,fill,names,mean,sd,a,b=prepare(train,test)
    assert np.isfinite(x).all() and np.isfinite(t).all()
    records=[]; preds=pd.DataFrame({'row_number':np.arange(1,len(t)+1),'Survived_true':target})
    for k in [3,5,7,11]:
        start=time.perf_counter(); pred=knn(x,y,t,k); elapsed=time.perf_counter()-start
        records.append(dict(k=k,seconds=elapsed,accuracy=float(np.mean(pred==target)),correct=int((pred==target).sum())))
        preds['KNN_'+str(k)]=pred
    curves={}; anns=[]
    for lr in [.1,.01,.001,.0001]:
        start=time.perf_counter();pred,loss,acc=ann(x,y,t,lr)
        anns.append(dict(lr=lr,accuracy=float(np.mean(pred==target)),correct=int((pred==target).sum()),
            initial_loss=loss[0],final_recorded_loss=loss[-1],train_accuracy=acc,seconds=time.perf_counter()-start))
        curves[str(lr)]=loss; preds['ANN_'+str(lr)]=pred
    result=dict(seed=SEED,epochs=3000,architecture=[x.shape[1],16,1],train_rows=len(x),test_rows=len(t),
        audit=audit,fill=fill,features=names,mean=mean,std=sd,knn=records,ann=anns,
        train_survived=int(y.sum()),test_survived=int(target.sum()),baseline=float(np.mean(target==0)),
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        machine=platform.platform(),hashes={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files})
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(curves).to_csv(out/'loss.csv',index_label='epoch_zero_based')
    preds.to_csv(out/'predictions.csv',index=False)
    a.to_csv(out/'train_clean.csv',index=False);b.to_csv(out/'test_clean.csv',index=False)
    print(json.dumps({k:result[k] for k in ['knn','ann','fill','features']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
