"""Independent train-only validation experiment with a causal diagonal state model."""
import os,time,json,copy
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)
torch.manual_seed(930)
np.random.seed(930)

def features(x):
 m=x[:,:,4].copy()
 for t in range(1,168):m[:,t]=np.where(m[:,t]==0,m[:,t-1],m[:,t])
 c=x[:,:,[0,1,2,3,5]]
 return np.concatenate([c,m[:,:,None],x[:,:,4:5],(c*c-1)/2,c*m[:,:,None]],axis=2)

class SSM(nn.Module):
 def __init__(self,nc,nh=24):
  super().__init__();self.nh=nh
  self.drive=nn.Sequential(nn.Linear(nc,32),nn.SiLU(),nn.Linear(32,nh))
  self.gate=nn.Linear(nc,nh)
  with torch.no_grad():
   self.gate.weight.zero_(); self.gate.bias.copy_(torch.linspace(-2,5,nh))
  self.init=nn.Parameter(torch.zeros(nh))
  self.out=nn.Sequential(nn.Linear(nh+nc,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,x):
  a=.8+.199*torch.sigmoid(self.gate(x))
  b=(1-a)*self.drive(x)
  cum=torch.cumprod(a,dim=1)
  h=cum*(torch.cumsum(b/cum,dim=1)+self.init)
  return self.out(torch.cat([h,x],dim=-1))[:,72:,0]

def main():
 x=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_x.npy'));y=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_y.npy'))
 ids=np.random.default_rng(2026).permutation(len(x));va=ids[:2000];tr=ids[2000:]
 z=features(x);zm=z[tr].mean((0,1));zs=z[tr].std((0,1))+1e-6;z=(z-zm)/zs
 mu=y[tr].mean();sd=y[tr].std();z=torch.tensor(z);yy=torch.tensor((y-mu)/sd)
 model=SSM(z.shape[-1]);opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=1e-5)
 best=1e9;hist=[];start=time.time();bs=256
 for ep in range(1,150):
  model.train();perm=np.random.permutation(tr)
  for st in range(0,len(tr),bs):
   ii=perm[st:st+bs];opt.zero_grad();pred=model(z[ii]);loss=(pred-yy[ii]).square().mean() if ep<80 else (pred-yy[ii]).abs().mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
  model.eval()
  with torch.no_grad():pv=torch.cat([model(z[ii]) for ii in np.array_split(va,12)]).numpy()*sd+mu
  mae=float(np.abs(pv-y[va]).mean());hist.append([ep,mae])
  if mae<best:
   best=mae;torch.save({'state':model.state_dict(),'mu':mu,'sd':sd,'zm':zm,'zs':zs,'nc':z.shape[-1],'epoch':ep},'work/ssm_best.pt');np.save('work/ssm_val.npy',pv)
  if ep%15==0:
   for pg in opt.param_groups:pg['lr']*=.8
  print(json.dumps({'epoch':ep,'val_mae':mae,'best':best,'elapsed':round(time.time()-start,1)}),flush=True)
  if ep>90 and ep-min(hist,key=lambda v:v[1])[0]>25:break
 json.dump(hist,open('work/ssm_metrics.json','w'))
if __name__=='__main__':main()
