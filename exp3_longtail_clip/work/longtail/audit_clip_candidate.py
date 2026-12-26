from pathlib import Path
import json,runpy
# Reuse functions without re-running the search script.
p=Path('work/longtail/improve_clip_final.py');s=p.read_text();ns={"__file__":str(p.resolve())};exec(compile(s[:s.index('configs=[]')],str(p),'exec'),ns)
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
O=ns['O'];r=json.loads((O/'results.json').read_text());w=r['winner'];b=r['baseline'];y=ns['y'];rows=[]
for seed in [31415,27182]:
 for fold,(ti,vi) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(np.arange(378),y)):
  a,_,_=ns['make_features'](ti,vi);p=ns['combine'](a,w);pred=ns['decode'](p,ns['counts_from_prior'](ti,len(vi)));base=ns['combine'](a,b).argmax(1)
  rows.append({'seed':seed,'fold':fold,'baseline_f1':f1_score(y[vi],base,average='macro',labels=range(10),zero_division=0),'candidate_f1':f1_score(y[vi],pred,average='macro',labels=range(10),zero_division=0)})
pd.DataFrame(rows).to_csv(O/'additional_split_audit.csv',index=False);summary={k:float(np.mean([v[k] for v in rows])) for k in ['baseline_f1','candidate_f1']};r['additional_split_audit']=dict(summary,seeds=[31415,27182],selection_used=False,note='Frozen candidate only; all 378 labeled images repartitioned; overlaps earlier development; robustness diagnostic, not blind test');(O/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print(summary,rows)
