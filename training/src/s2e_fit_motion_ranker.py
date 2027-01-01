"""Fit transport parameter selection and pre-handoff classifiers on simulator branches."""
import numpy as np,torch,json,sys,os
from torch import nn
from pathlib import Path
from collections import defaultdict
from s2e_motion_features import *
F=Path('out');J=os.environ['SCENE2EXPERT_JOB'];dev='cuda'
torch.manual_seed(13219);torch.set_num_threads(2)
def fit(a,b,n,weights=None,hidden=(96,64)):
    x=torch.as_tensor(np.array(a),device=dev,dtype=torch.float32)
    y=torch.as_tensor(np.array(b),device=dev,dtype=torch.float32)
    w=(y>=0).float()
    if weights is not None:w*=torch.as_tensor(np.array(weights),device=dev,dtype=torch.float32)
    net=nn.Sequential(nn.Linear(x.shape[-1],hidden[0]),nn.SiLU(),nn.Linear(*hidden),nn.SiLU(),nn.Linear(hidden[1],y.shape[-1])).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002,fused=True)
    for it in range(n):
        I=torch.randint(len(x),(min(len(x),384),),device=dev)
        z=net(x[I]);loss=nn.functional.binary_cross_entropy_with_logits(z,y[I].clamp(0,1),weight=w[I],reduction='sum')/w[I].sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    print('trained',len(x),sum(t.numel()for t in net.parameters()),float(loss.detach()),flush=True)
    return [[m.weight.detach().cpu().tolist(),m.bias.detach().cpu().tolist()]for m in net if isinstance(m,nn.Linear)]
def build(records):
    X=[];Y=[];T=[];sd=[];cost=[]
    for seed,r in records.items():
        a=r[0];t=10*a['s']+a['i']
        x=features(t,a['obs']);y=np.full(128,-1.);c=np.full(128,0.)
        for e in r:
            k=e['code'];y[k]=int(e['success']);c[k]=e['n']
        X.append(x);Y.append(y);sd.append(seed);T.append(t);cost.append(c)
    return tuple(map(np.array,(X,Y,T,sd,cost)))
def ranking(reg,X,T):
    out=[]
    for x,t in zip(X,T):
        p=np.array(reg['prior'][str(t)])
        y=mlp(reg['rank'],x)
        out.append([np.argmax(p),np.argmax(y-(p<0)*5),np.argmax(.38*y+.62*p)])
    return np.array(out)
def train(R,stages):
    X,Y,T,S,C=build(R)
    reg=dict(prior={},best={},eyes=['initial_cnn_'+str(i)for i in range(7)])
    stats={}
    for t in range(40):
        y=Y[T==t];c=C[T==t]
        n=(y>=0).sum(0);h=(y==1).sum(0)
        p=(h+.5)/(n+1)-.00009*(c*(y==1)).sum(0)/np.maximum(1,h)
        p[n<max(2,.33*n.max())]=-5.
        reg['best'][str(t)]=int(np.argmax(p));reg['prior'][str(t)]=p.tolist()
        stats[str(t)]=[len(y),int(n.sum()),int(h.sum()),int(np.any(y>0,1).sum()),int(h.max()),int(np.argmax(p))]
    reg['rank']=fit(X,Y,500)
    ret={}
    for key,stage in [('hold',0),('release',1)]:
        A,B=[],[]
        for z in stages:
            use=(z['stage']==stage)&np.isin(z['seed'],S)
            A.extend(z['x'][use]);B.extend(z['ok'][use])
        reg[key]=fit(A,np.array(B)[:,None],750,hidden=(48,24));ret[key]=[len(A),int(sum(B))]
    return reg,stats,ret
if __name__=='__main__':
    gfiles=sys.argv[1].split(',');names=sys.argv[2:];R=defaultdict(list)
    for name in names:
        for e in json.load(open(F/(name+'.json')))['rows']:
            t=10*e['s']+e['i']
            if name=='search_grid' and t in [21,22,31,32,34,35,36,38]:continue
            if name=='search_reach':e['code']+=32
            if name=='search_contacts':e['code']+=64
            if name=='search_edges':e['code']+=96
            R[e['seed']].append(e)
    stages=[dict(np.load(F/(n+'.npz')))for n in gfiles]
    A={k:v for k,v in R.items() if k%5!=3};B={k:v for k,v in R.items() if k%5==3}
    tmp,_,_=train(A,stages);X,Y,T,S,C=build(B)
    choice=ranking(tmp,X,T)
    # Held-out choices can only be evaluated against actions actually attempted on that parent.
    for h,(x,t) in enumerate(zip(X,T)):
        p=np.array(tmp['prior'][str(t)]);z=mlp(tmp['rank'],x)
        for l,f in enumerate([p,z,z*.38+p*.62]):
            choice[h,l]=np.argmax(np.where(Y[h]>=0,f,-99))
    val={'n':len(S),'available':int((Y.max(1)>0).sum()),'by_mode':[int((Y[np.arange(len(X)),c]>0).sum())for c in choice.T]}
    for key,stage in [('hold',0),('release',1)]:
        mat=np.zeros((2,2),int)
        for z in stages:
            ii=(z['stage']==stage)&np.isin(z['seed'],S)
            W=[(np.array(w),np.array(b))for w,b in tmp[key]]
            for x,b in zip(z['x'][ii],z['ok'][ii]):mat[b,int(mlp(W,x)[0]>=.5)]+=1
        val[key]=mat.tolist()
    print('held',val,flush=True)
    reg,stats,labels=train(R,stages)
    ret=dict(reg=reg,groups=stats,labels=labels,val=val,sources=names,gates=gfiles)
    (F/(J+'.json')).write_text(json.dumps(ret))
    print('ready',len(R),sum(map(len,R.values())),labels)
