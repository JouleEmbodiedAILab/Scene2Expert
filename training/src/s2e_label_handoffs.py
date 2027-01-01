"""Extract grasp and handoff supervision from complete source simulations. No hidden data in features."""
import numpy as np, json,sys,os,io,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from s2e_visual_groups import *
from s2e_motion_features import *
def one(arg):
    name,fn,rows=arg;out=[]
    with zipfile.ZipFile(Path('samples')/name/fn)as z:
        for r in rows:
            t=10*r['s']+r['i'];G=group(r['s'],r['i'])
            if all(e[1]!='lift' for e in r['events']):continue
            with np.load(io.BytesIO(z.read(r['stem']+'.npz'))) as d:
                truth=d['truth'];role=d['role'];seq=[]
                for e in r['events']:
                    j=e[0];k=int(role[j-1])
                    if e[1]=='over':seq=[]
                    seq.append(e)
                    if e[1]not in ['lift','lower']:continue
                    idx=k
                    if t in (34,35,36) and name not in ('search_grid','search_transfer') and r['code']>=16:idx=1-idx
                    names=list(r['obs'])
                    if idx>=len(names):continue
                    c=CHANNELS[G].index(names[idx]);h=truth[j,c,2]-truth[0,c,2]
                    if e[1]=='lift':target=int(h>.038)
                    else:
                        if t>=20 and not r['success'] and k<r['role']:continue
                        target=int(r['success'])
                    out.append((r['seed'],t,int(e[1]=='lower'),target,gfeatures(t,seq,k)))
    return out
if __name__=='__main__':
    tasks=[];folder=Path('out')
    for name in sys.argv[1:]:
        groups=defaultdict(list)
        for r in json.load(open(folder/(name+'.json')))['rows']:groups[r['file']].append(r)
        tasks.extend([(name,k,v)for k,v in groups.items()])
    with ProcessPoolExecutor(14)as p:data=sum(p.map(one,tasks),[])
    a,b,c,d,e=map(np.array,zip(*data))
    np.savez(folder/(os.environ['SCENE2EXPERT_JOB']+'.npz'),seed=a,task=b,stage=c,ok=d,x=e)
    print(len(a),int(d.sum()),flush=True)
