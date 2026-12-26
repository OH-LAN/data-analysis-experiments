import os
"""Refine the train-only TCN checkpoint for the stated MAE objective."""
from train_tcn import TCN, features
import torch, numpy as np, time, json
torch.set_num_threads(2)
torch.manual_seed(836);np.random.seed(836)
x=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_x.npy'));y=np.load(os.path.join(os.environ['OILTEMP_DATA_DIR'], 'train_y.npy'))
ids=np.random.default_rng(2026).permutation(len(x));va=ids[:2000];tr=ids[2000:]
c=torch.load('work/tcn_best.pt',weights_only=False)
mu,sd=c['mu'],c['sd'];z=torch.tensor(features(x)); yy=torch.tensor((y-mu)/sd)
model=TCN(c['nc']);model.load_state_dict(c['state'])
opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1e-5)
start=time.time();best=float(np.abs(np.load('work/tcn_val.npy')-y[va]).mean());hist=[]
for ep in range(1,26):
 model.train();perm=np.random.permutation(tr)
 for off in range(0,len(tr),192):
  ix=perm[off:off+192];opt.zero_grad();p=model(z[ix]);loss=(p-yy[ix]).abs().mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
 model.eval()
 with torch.no_grad():pv=torch.cat([model(z[i]) for i in np.array_split(va,16)]).numpy()*sd+mu
 mae=float(np.abs(pv-y[va]).mean());hist.append([ep,mae])
 if mae<best:
  best=mae;c.update(state=model.state_dict(),refine_epoch=ep);torch.save(c,'work/tcn_best.pt');np.save('work/tcn_val.npy',pv)
 if ep%8==0:
  for pg in opt.param_groups:pg['lr']*=.65
 print(json.dumps({'refine_epoch':ep,'mae':mae,'best':best,'elapsed':round(time.time()-start,1)}),flush=True)
json.dump(hist,open('work/tcn_refine_metrics.json','w'))
