import os
"""Refit selected models using all labelled data, then predict each test sample.

Test inputs never fit a transform or a parameter. No operation aggregates over
test samples. The CSV uses the untouched template identifiers and column names.
"""
import csv, json, time, pathlib, copy
import numpy as np
import torch
from train_tcn import TCN, features as tcn_features
from ssm_train import SSM, features as ssm_features

torch.set_num_threads(2)
torch.manual_seed(6027);np.random.seed(6027)
DATA=pathlib.Path(os.environ['OILTEMP_DATA_DIR'])

def load_model(kind):
    c=torch.load(f'work/{kind}_best.pt',weights_only=False)
    m=TCN(c['nc']) if kind=='tcn' else SSM(c['nc'])
    m.load_state_dict(c['state'])
    return m,c

def encode(kind,x,c):
    if kind=='tcn':return torch.from_numpy(tcn_features(x))
    return torch.from_numpy((ssm_features(x)-c['zm'])/c['zs'])

def predict(kind,m,c,x):
    m.eval()
    with torch.no_grad():
        return m(encode(kind,x,c)).numpy()*c['sd']+c['mu']

def main():
    x=np.load(DATA/'train_x.npy');y=np.load(DATA/'train_y.npy')
    va=np.random.default_rng(2026).permutation(len(x))[:2000]
    pv=[np.load(f'work/{k}_val.npy') for k in ['tcn','ssm']]
    choices=[]
    for w in np.arange(0,1.01,.1):
        err=float(np.abs((1-w)*pv[0]+w*pv[1]-y[va]).mean())
        choices.append((err,float(w)))
    score,w_ssm=min(choices)
    print(json.dumps({'heldout_mae':score,'ssm_weight':w_ssm,'tcn_mae':float(np.abs(pv[0]-y[va]).mean()),'ssm_mae':float(np.abs(pv[1]-y[va]).mean())}),flush=True)
    models={};start=time.time()
    for kind in ['tcn','ssm']:
        m,c=load_model(kind);z=encode(kind,x,c);yy=torch.tensor((y-c['mu'])/c['sd'])
        opt=torch.optim.AdamW(m.parameters(),lr=.00015 if kind=='tcn' else .0002,weight_decay=1e-5)
        # Fit the newly included validation samples while retaining the validated
        # representation; a small learning rate limits changes to the estimator.
        for ep in range(1,7):
            m.train();perm=np.random.permutation(len(x));total=0.
            for off in range(0,len(x),192 if kind=='tcn' else 256):
                ix=perm[off:off+(192 if kind=='tcn' else 256)]
                opt.zero_grad();loss=(m(z[ix])-yy[ix]).abs().mean();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step();total+=loss.item()*len(ix)
            print(json.dumps({'model':kind,'all_data_epoch':ep,'training_mae':total/len(x)*float(c['sd']),'elapsed':round(time.time()-start,1)}),flush=True)
            if ep==3:
                for pg in opt.param_groups:pg['lr']*=.5
        c['state']=m.state_dict();torch.save(c,f'work/{kind}_final.pt');models[kind]=(m,c)
        del z,yy
    del x,y
    with open(DATA/'sample_submission.csv',encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);header=next(reader);identifiers=[row[0] for row in reader]
    test=np.load(DATA/'test_x.npy',mmap_mode='r')
    assert test.shape==(3389,168,6) and len(identifiers)==len(test) and len(header)==97
    weights={'tcn':1-w_ssm,'ssm':w_ssm}
    def infer(xx):
        return sum(weights[k]*predict(k,*models[k],xx) for k in models)
    # Ensure batching cannot change a sample's prediction.
    single=infer(np.asarray(test[:1]));batch=infer(np.asarray(test[:8]))[:1]
    assert np.allclose(single,batch,rtol=1e-5,atol=1e-5)
    out=pathlib.Path('outputs/submission.csv')
    count=0
    with out.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(header)
        for off in range(0,len(test),128):
            p=infer(np.asarray(test[off:off+128]));assert p.shape==(min(128,len(test)-off),96)
            assert np.isfinite(p).all()
            for j,row in enumerate(p):
                writer.writerow([identifiers[off+j]]+[format(float(v),'.6f') for v in row]);count+=1
    assert count==3389
    json.dump({'validation_samples':2000,'validation_seed':2026,'heldout_mae':score,'weights':weights,'final_training':'validation checkpoint + six low-rate epochs using all 13673 labelled samples','output_rows':count,'output_predictions':count*96,'test_statistics_used':False,'test_external_data_used':False},open('work/final_run.json','w'),ensure_ascii=False,indent=2)
    print('Saved outputs/submission.csv',flush=True)

if __name__=='__main__':main()
