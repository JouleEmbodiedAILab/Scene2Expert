"""Training only. Sample candidate grasps and view in the source simulator."""
from s2e_placement import *
from s2e_rim_grasp import SpatialControl
import torch,zipfile,io
torch.set_num_threads(1)
def proposal(code):
    ang=(code%8)*np.pi/4
    yaw=(ang+np.pi/2)%np.pi-np.pi/2
    return dict(delta=(.034*np.array([-np.sin(ang),np.cos(ang)])).tolist(),yaw=yaw,dz=[.001,.013,-.008][code//8])
def scan(pts):
    def score(view):
        x,y,z=view
        extent=(z+.097-pts[:,:,2])*np.tan(np.deg2rad(37.5))
        ratio=np.abs((pts[:,:,:2]-[x+.05,y])/extent[:,:,None])
        return np.quantile(ratio.max(axis=(1,2)),.85)
    return min(VIEWS,key=score)
class Teacher(SpatialControl):
    def run(self):
        pos=np.asarray(self.cfg['view'])
        yield from self.move('survey',pos[:2],pos[2],limit=35)
        self.xy=self.labels[:,:2].copy()
        yield from self.transfer(*self.labels[:,2])
def worker(cfg):
    i,block,num,ncodes=cfg
    base=18022230+1000*i
    e=env_init(i,base);rows=[];r=roots(e)
    try:
        tr=[]
        for j in range(num):
            init(e,i,base+j,float(j%2));tr.append(pair(e,r))
        view=scan(np.asarray(tr))
        archive=DATA/(JOB+f'_{i}_{block}.zip')
        with zipfile.ZipFile(archive,'w',8,compresslevel=1) as zz:
            for code in range(block,ncodes,2):
                conf=dict(**proposal(code),view=view)
                for j in range(num):
                    seed=base+j
                    audit=[];o=init(e,i,seed,float(j%2),audit=audit)
                    p=Teacher(None,lang(i),conf);p.labels=pair(e,r)
                    d=e.sim.data
                    vs=[feedback(o)];qs=[d.qpos.copy()];aims=[];us=[];ss=[];ack=[];trace=[p.labels];done=False
                    while len(us)<220:
                        u=p.step(vs[-1])
                        if u is None:break
                        aims.append(p.aim);ss.append(p.stage);us.append(u)
                        o,reward,done,_=e.step(u.tolist())
                        vs.append(feedback(o));qs.append(d.qpos.copy());ack.append([float(reward),bool(done)])
                        trace.append(pair(e,r))
                        if done:break
                    end=trace[-1]
                    stem=f'{i}_{j}_{code}'
                    buf=io.BytesIO()
                    np.savez(buf,proprio=vs,qpos=qs,action=us,aim=aims,stage=ss,ack=ack,truth=trace)
                    zz.writestr(stem+'.npz',buf.getvalue())
                    rows.append(dict(id=stem,reset=audit,seed=seed,code=code,task=i,source=p.labels.tolist(),gap=p.gap,steps=len(us),
                         success=bool(done),dist=float(np.linalg.norm(end[0,:2]-end[1,:2])),lift=float(np.max(np.array(trace)[:,0,2])-p.labels[0,2]),
                         last=ss[-1],file=archive.name,view=view))
                if code in (0,1,8,9):print('contact',i,code,[r['success'] for r in rows[-num:]],np.round(tr[0][0],3),flush=True)
    finally:e.close()
    return rows
if __name__=='__main__':
    num,ncodes,nw=map(int,sys.argv[1:])
    with ProcessPoolExecutor(nw,mp_context=mp.get_context('fork'))as pool:
        rows=sum(list(pool.map(worker,[(i,b,num,ncodes)for b in range(2)for i in range(10)])),[])
    def quality(group):
        return sum(x['success']for x in group),-np.median([r['dist'] for r in group]),-np.mean([r['steps']for r in group])
    pars={}
    for i in range(10):
        g=[[x for x in rows if x['task']==i and x['code']==c]for c in range(ncodes)]
        best=max(range(ncodes),key=lambda c:quality(g[c]))
        pars[lang(i)]=dict(**proposal(best),view=g[best][0]['view'])
        print(i,best,[quality(q)[0] for q in g],flush=True)
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(rows=rows,selected=pars,raw_dir=str(DATA))))
