"""Select motion priors using development rollouts in original LIBERO."""
import json,os
from pathlib import Path
p=Path('out')
r=json.load(open(p/'rank_final.json'));reg=r['reg'];selection={}
models=['evaluate_final','evaluate_extended','evaluate_initial']
cases=[json.load(open(p/(m+'.json')))['rows'] for m in models]
for t in range(40):
    v=[[x for x in q if x['s']*10+x['i']==t]for q in cases]
    h=[sum(x['success']for x in a)for a in v]
    m=h.index(max(h));actions=set(x['extra'].get('picked',x['code'])for x in v[m])
    if h[m]-h[0]>=2 and len(actions)==1:
        k=next(iter(actions))
        selection[t]=[models[m],h,k]
        original=json.load(open(p/(['rank_final','rank_extended','rank_initial'][m]+'.json')))['reg']['prior'][str(t)]
        # Recover the score of the registered candidate from its original training library.
        # The sample-count threshold can exclude this candidate from the expanded set.
        if original[k]<0:raise ValueError('candidate missing from its original motion set')
        reg['prior'][str(t)]=[original[k] if j==k else -5 for j in range(len(reg['prior'][str(t)]))]
        reg['best'][str(t)]=k
r['calibration']=selection
(p/(os.environ['SCENE2EXPERT_JOB']+'.json')).write_text(json.dumps(r))
print(selection)
