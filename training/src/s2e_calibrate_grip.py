"""Choose contact height from source simulation. XY at deployment must come from perception."""
from s2e_source_scene import *
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import zipfile,io
def layout(e,i,roots,seed,mode):
    random.seed(seed);np.random.seed(seed);e.seed(seed)
    o=settle(e);q=e.sim.data.qpos.copy()
    if mode:
        place(e,roots,q,np.random.default_rng(seed*3+71),mode)
        for _ in range(10):o=e.step([0.]*6+[-1.])[0]
    return o
class Roll:
    def __init__(self,e,o):
        self.e=e;self.v=feedback(o)
        self.vectors=[self.v];self.steps=[];self.actions=[];self.targets=[];self.ack=[]
        self.done=False;self.images=[];self.frames=[];self.gap=None;self.db=[]
    def move(self,k,xy,z,g=-1,cap=.80,limit=40,eps=.006):
        p=np.r_[xy,z]
        for t in range(limit):
            if self.done or len(self.steps)>=280:return
            if t>=3 and np.linalg.norm(p-self.v[:3])<eps and abs(self.v[3])>.999:break
            u=control(self.v,p,g,cap)
            self.steps.append(k);self.actions.append(u);self.targets.append(np.r_[p,g])
            o,r,self.done,_=self.e.step(u.tolist())
            self.ack.append((float(r),bool(self.done)));self.v=feedback(o);self.vectors.append(self.v)
        if k=='lift':self.gap=float(np.ptp(self.v[-2:]))
    def save(self,z,key,initial,actual):
        buf=io.BytesIO()
        np.savez(buf,initial=initial,xyz_truth=actual,proprio=self.vectors,stage=self.steps,
             action=self.actions,target=self.targets,ack=self.ack,rgb=self.images,frame_t=self.frames)
        z.writestr(key+'.npz',buf.getvalue())
def transfer(sim,a,b,h):
    sim.move('over',a,.285)
    sim.move('approach',a,h+.061,cap=.54,eps=.004)
    sim.move('descend',a,h,cap=.31,limit=22,eps=.0018)
    sim.move('grip',a,h,1,limit=12,eps=0)
    sim.move('lift',a,.296,1,cap=.54,limit=40)
    sim.move('transfer',b,.296,1,cap=.72,limit=66)
    sim.move('lower',b,.17+h,1,cap=.40,limit=20)
    sim.move('release',b,.17+h,-1,limit=12,eps=0)
    sim.move('withdraw',b,.32,limit=18)
def group(arg):
    i,k,n=arg
    seed=410090+i*1000+10*k
    e=env_init(i,seed)
    rows=[]
    try:
        roots=ids(e)
        for j in range(n):
            o=layout(e,i,roots,seed+j,[0,1,2,3][j%4])
            truth=labels(e,roots);h0=truth[i,2]
            h=float(np.clip(h0+[-.013,0,.014,.030,.047][k],.005,.130))
            r=Roll(e,o);transfer(r,truth[i,:2],truth[10,:2],h)
            end=labels(e,roots)
            rows.append(dict(i=i,k=k,seed=seed+j,source=truth[i].tolist(),basket=truth[10].tolist(),
                         h=h,success=bool(r.done),steps=len(r.steps),gap=r.gap,dist=float(np.linalg.norm(end[i,:2]-truth[10,:2]))))
    finally:e.close()
    print('class',i,'offset',k,sum(x['success'] for x in rows),'/',len(rows),flush=True)
    return rows
if __name__=='__main__':
    n,workers=map(int,sys.argv[1:])
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'))as p:
        results=list(p.map(group,[(i,k,n)for k in range(5)for i in range(10)]))
    rows=sum(results,[]);clean=[]
    for i,name in enumerate(NAMES[:-1]):
        groups=[g for g in results if g[0]['i']==i]
        def quality(g):return (sum(x['success'] for x in g),-float(np.median([x['dist']for x in g])),-abs(g[0]['k']-1))
        best=max(groups,key=quality);base=[r for g in groups for r in g if (r['seed']-410090-i*1000-10*r['k'])%4==0]
        clean.append(dict(item=name,h=float(np.median([x['h']for x in best])),best=best[0]['k'],counts=[quality(g)[0]for g in groups],
            blind_a=np.mean([r['source'][:2]for r in base],axis=0).tolist(),blind_b=np.mean([r['basket'][:2]for r in base],axis=0).tolist()))
    print('best',[(m['item'],round(m['h'],3),m['counts'])for m in clean])
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(config=clean,rows=rows,source=str(SRC),entry=Path(__file__).name)))
