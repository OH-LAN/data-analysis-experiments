"""Validation-only causal convolution experiment. No test set is loaded."""
import os, time, json, copy
import numpy as np
import torch
from torch import nn
torch.set_num_threads(3)
torch.manual_seed(2026)
np.random.seed(2026)

def features(x):
    x=x.copy()
    mode=x[:,:,4].copy()
    for t in range(1,168):
        mode[:,t]=np.where(mode[:,t]==0,mode[:,t-1],mode[:,t])
    cont=x[:,:,[0,1,2,3,5]]
    return np.concatenate([cont,mode[:,:,None],x[:,:,4:5],
        (cont**2-1)/2,cont*mode[:,:,None]],axis=2).transpose(0,2,1).copy()

class Block(nn.Module):
    def __init__(self,c,d):
        super().__init__(); self.conv=nn.Conv1d(c,c,3,dilation=d,padding=2*d)
        self.mix=nn.Conv1d(c,c,1); self.d=d
    def forward(self,x):
        h=self.conv(x)[:,:,:x.shape[2]]
        return x+self.mix(torch.nn.functional.silu(h))*.2

class TCN(nn.Module):
    def __init__(self,nc):
        super().__init__(); self.start=nn.Conv1d(nc,24,1)
        self.blocks=nn.ModuleList([Block(24,d) for d in [1,2,4,8,16,32,64]])
        self.out=nn.Sequential(nn.Conv1d(24,24,1),nn.SiLU(),nn.Conv1d(24,1,1))
    def forward(self,x):
        h=self.start(x)
        for b in self.blocks:h=b(h)
        return self.out(h)[:,0,72:]

def main():
    x=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_x.npy'))
    y=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_y.npy'))
    ids=np.random.default_rng(2026).permutation(len(x)); va=ids[:2000]; tr=ids[2000:]
    z=features(x); mu=y[tr].mean(); sd=y[tr].std()
    z=torch.tensor(z); yy=torch.tensor((y-mu)/sd)
    model=TCN(z.shape[1]); optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4)
    best=1e9; hist=[]; start=time.time(); bs=128
    for ep in range(1,19):
        model.train(); perm=np.random.permutation(tr); losses=[]
        for offset in range(0,len(tr),bs):
            ix=perm[offset:offset+bs]; optim.zero_grad(); pred=model(z[ix])
            loss=(pred-yy[ix]).square().mean() if ep<45 else (pred-yy[ix]).abs().mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); optim.step();losses.append(loss.item())
        model.eval()
        with torch.no_grad():pv=torch.cat([model(z[i]) for i in np.array_split(va,16)]).numpy()*sd+mu
        mae=float(np.abs(pv-y[va]).mean()); hist.append([ep,mae])
        if mae<best:
            best=mae; torch.save({'state':model.state_dict(),'mu':mu,'sd':sd,'nc':z.shape[1],'epoch':ep},'work/tcn_best.pt'); np.save('work/tcn_val.npy',pv)
        if ep%10==0:
            for pg in optim.param_groups:pg['lr']*=.72
        print(json.dumps({'epoch':ep,'val_mae':mae,'best':best,'elapsed':round(time.time()-start,1)}),flush=True)
        if ep>40 and ep-min(hist,key=lambda v:v[1])[0]>20:break
    json.dump(hist,open('work/tcn_metrics.json','w'))
if __name__=='__main__':main()
