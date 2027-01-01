"""Learn confidence of stable transport after a missed grip from source-only rollouts."""
from s2e_fit_extended_ranker import fit,mlp,F,J,np,json,sys,defaultdict
import torch
groups=defaultdict(list)
for key in sys.argv[1:]:
    for r in json.load(open(F/(key+'.json')))['rows']:groups[r['seed']].append(r)
D=[sorted(q,key=lambda r:r['code'])for q in groups.values() if len(q)==25]
sd=np.array([q[0]['seed']for q in D])
X=np.array([q[0]['x']for q in D])
Y=np.array([[int(r['success'])for r in q]for q in D])
C=np.array([[int(r['success'])for r in q]for q in D])
role=np.array([q[0]['role']for q in D])
# Include vertical contact error and descent lag on the first approach.
def train(u):
    return fit(X[u],.9*Y[u]+.1*C[u],200,hidden=(48,32))
def report(u,a):
    rows=np.arange(len(a))[u]
    return dict(n=int(sum(u)),baseline=int(Y[u,0].sum()),any=int(Y[u].any(1).sum()),pred=int(Y[rows,a[u]].sum()),gripped=int(C[rows,a[u]].sum()))
a=np.zeros(len(X),int)
for fold in range(5):
    # Entire source scenes with one perturbation seed held together.
    v=sd%5==fold
    w=train(~v)
    a[v]=(.40*np.array([mlp(w,x) for x in X[v]])+.60*Y[~v].mean(0)).argmax(-1)
stats={str(r):report(role==r,a)for r in [0,1]}
stats.update(prior=Y.sum(0).tolist(),all=report(sd>=0,a),n_actions=int(Y.size),positive=int(Y.sum()),contact=int(C.sum()),input=X.shape[1],weights='full source success')
reg=json.load(open(F/'regrasp_scores.json'))['reg']
reg['seat']=train(sd>=0);reg['seat_prior']=Y.mean(0).tolist()
(F/(J+'.json')).write_text(json.dumps(dict(reg=reg,source=sys.argv[1:],stats=stats,held=list(zip(sd.tolist(),a.tolist())))))
print(stats,flush=True)
