"""Compare fusion and known-prior decoding using training-only CV. No platform labels."""
from pathlib import Path
import time,json
import numpy as np,pandas as pd,joblib
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score,accuracy_score,classification_report
P=Path(__file__).resolve().parent;D=P/'student_package';O=Path('outputs/长尾图像分类_CLIP再改进');O.mkdir(exist_ok=True);start=time.time();f=np.load('outputs/长尾图像分类_CLIP改进版/clip_features.npz');X=f['image'];y=pd.read_csv(D/'train.csv').label.to_numpy();te=pd.read_csv(D/'sample_submission.csv');ids=f['image_ids'];assert ids[378:].tolist()==te.image_id.tolist();zs=softmax(float(f['logit_scale'])*X@f['text_ensemble'].T,axis=1)
def counts_from_prior(ii,n):
 a=np.bincount(y[ii],minlength=10)/len(ii)*n;k=np.floor(a).astype(int);k[np.argsort(-(a-k),kind='stable')[:n-k.sum()]]+=1;return k

def decode(prob,counts):
 slots=np.repeat(np.arange(10),counts);rows,cols=linear_sum_assignment(-np.log(np.clip(prob[:,slots],1e-12,1)));out=np.empty(len(prob),int);out[rows]=slots[cols];return out

def make_features(ti,vi):
 lr=make_pipeline(Normalizer(),LogisticRegression(C=1000,max_iter=3000,random_state=42));lr.fit(X[ti],y[ti]);sv=make_pipeline(Normalizer(),SVC(C=100,kernel='rbf',class_weight='balanced',decision_function_shape='ovr'));sv.fit(X[ti],y[ti]);a={'text':zs[vi],'lr':lr.predict_proba(X[vi]),'svm':softmax(sv.decision_function(X[vi]),axis=1)}
 for beta in [10,30]:
  affinity=np.exp(beta*(X[vi]@X[ti].T-1));scores=np.stack([affinity[:,y[ti]==c].sum(1) for c in range(10)],axis=1);a['cache'+str(beta)]=scores/scores.sum(1,keepdims=True)
 return a,lr,sv

def combine(a,r):
 return sum(weight*a[key] for key,weight in r['weights'].items())
configs=[]
for w in [.25,.4,.5,.6,.75]:configs.append({'name':f'LR{w:g}_text','weights':{'lr':w,'text':1-w}})
for w in [.25,.5,.75]:configs.append({'name':f'SVM{w:g}_text','weights':{'svm':w,'text':1-w}})
for beta in [10,30]:
 for w in [.2,.4]:configs.append({'name':f'cache{beta}_{w:g}','weights':{'cache'+str(beta):w,'lr':(1-w)*.5,'text':(1-w)*.5}})
configs += [{'name':'text_LR_SVM','weights':{'text':.4,'lr':.3,'svm':.3}},{'name':'LR_SVM','weights':{'lr':.5,'svm':.5}}]
configs=[dict(r,constrained=c) for r in configs for c in [False,True]];dev,hold=train_test_split(np.arange(378),test_size=.25,stratify=y,random_state=42);folds=[(dev[a],dev[b]) for seed in [42,2026] for a,b in StratifiedKFold(3,shuffle=True,random_state=seed).split(dev,y[dev])];scores=[[] for _ in configs];oof=[[] for _ in configs]
for fi,(ti,vi) in enumerate(folds):
 a,_,_=make_features(ti,vi);cnt=counts_from_prior(ti,len(vi))
 for k,r in enumerate(configs):
  p=combine(a,r);pr=decode(p,cnt) if r['constrained'] else p.argmax(1);scores[k].append(float(f1_score(y[vi],pr,average='macro',labels=range(10),zero_division=0)));oof[k].append((vi,pr))
 print('FOLD',fi,'best average',max(np.mean(s) for s in scores),flush=True)
records=[dict(r,cv_f1=float(np.mean(s)),cv_std=float(np.std(s)),fold_scores=s) for r,s in zip(configs,scores)];bestindex=max(range(len(records)),key=lambda k:records[k]['cv_f1']);w=records[bestindex].copy();baseline=next(r for r in records if r['name']=='LR0.5_text' and not r['constrained']);print('SELECTED',w,flush=True)
a,_,_=make_features(dev,hold);hp=decode(combine(a,w),counts_from_prior(dev,len(hold))) if w['constrained'] else combine(a,w).argmax(1);bp=combine(a,baseline).argmax(1);w['holdout_f1']=float(f1_score(y[hold],hp,average='macro',labels=range(10),zero_division=0));w['holdout_accuracy']=float(accuracy_score(y[hold],hp));baseline['holdout_f1']=float(f1_score(y[hold],bp,average='macro',labels=range(10),zero_division=0));
pd.DataFrame({'image_id':ids[hold],'true_label':y[hold],'baseline':bp,'candidate':hp}).to_csv(O/'holdout_predictions.csv',index=False)
a,lr,sv=make_features(np.arange(378),np.arange(378,756));prob=combine(a,w);pr=decode(prob,np.bincount(y,minlength=10)) if w['constrained'] else prob.argmax(1);sub=te.copy();sub['label']=pr.astype(int);sub.to_csv(O/'submission_CLIP改进候选.csv',index=False);assert sub.image_id.tolist()==te.image_id.tolist() and sub.label.between(0,9).all() and not sub.isna().any().any();np.savez_compressed(O/'prediction_scores.npz',probabilities=prob,image_ids=te.image_id.to_numpy(),known_counts=np.bincount(y,minlength=10));joblib.dump({'lr':lr,'svm':sv,'configuration':w},O/'classifiers.joblib');pd.DataFrame(records).to_csv(O/'cv_search.csv',index=False)
rows=[]
for fold,(vi,pr) in enumerate(oof[bestindex]):
 for ii,pp in zip(vi,pr):rows.append({'repeat':fold//3,'fold':fold%3,'image_id':ids[ii],'true_label':int(y[ii]),'prediction':int(pp)})
pd.DataFrame(rows).to_csv(O/'development_oof.csv',index=False);result={'winner':w,'baseline':baseline,'candidates':records,'holdout_per_class':classification_report(y[hold],hp,labels=range(10),output_dict=True,zero_division=0),'test_counts':sub.label.value_counts().sort_index().to_dict(),'different_from_baseline':int(np.sum(sub.label.to_numpy()!=pd.read_csv('outputs/长尾图像分类_三份备选/03_CLIP融合方案.csv').label.to_numpy())),'platform_baseline_user_reported':.58,'uploaded':False,'elapsed_seconds':time.time()-start,'validation_note':'CV counts derived from training fold prior only, not validation labels. Test exact counts from PPT same class proportions and equal sample size.'};(O/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('DONE',w,'baseline',baseline,flush=True)
