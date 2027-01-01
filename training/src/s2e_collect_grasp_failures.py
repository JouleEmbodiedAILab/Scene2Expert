"""Fork after survey for counterfactual source actions. Environment handles never pass to the deployed policy."""
from s2e_render_keypoints import *
from s2e_task_roles import *
import io,zipfile,traceback
def regs():
    return dict(height={x['item']:x['h'] for x in json.load(open(OUT/'grip_heights.json'))['config']},rim=list(json.load(open(OUT/'rim_grasps.json'))['selected'].values()))
def reset_world(e,s,i,seed,scale,physical=True):
    m=e.sim.model;d=e.sim.data
    if not hasattr(e,'_source_params'):
        e._source_params=(m.body_mass.copy(),m.body_inertia.copy(),m.geom_friction.copy(),m.dof_damping.copy(),m.body_pos.copy())
    mass,inertia,fric,damp,body=e._source_params
    m.body_pos[:]=body;m.body_mass[:]=mass;m.body_inertia[:]=inertia;m.geom_friction[:]=fric;m.dof_damping[:]=damp
    rg=np.random.default_rng(seed+550);random.seed(seed);np.random.seed(seed);e.seed(seed)
    r=sp.roots(e)
    if physical and scale:
        for h,b in r.values():
            mult=rg.uniform(.60,1.42);m.body_mass[b]*=mult;m.body_inertia[b]*=mult
        m.geom_friction[:,0]*=rg.uniform(.68,1.32)
        m.dof_damping[9:]*=rg.uniform(.63,1.4)
    if s==1:
        o=sp.init(e,i,seed,scale)
    else:
        o=settle(e)
        if scale:
            base=d.qpos.copy()
            if s==0:place(e,ids(e),base,rg,3 if scale>.65 else 1)
            else:perturb(e,r,rg,.034*scale,.18*scale)
    if scale:
        d.qpos[:7]+=rg.normal(0,.038*scale,7);d.qvel[:]=0;e.sim.forward()
        for _ in range(12):o=e.step([0.]*6+[-1.])[0]
    return o
def extract(e,s,i):
    g=group(s,i);loc=refs(e,g,i);xyz=points(e,loc)
    return {CHANNELS[g][j]:xyz[j] for j in loc},loc
def drive(e,v,p,cap,loc,record=False,noise=None):
    d=e.sim.data;done=False;steps=[];u=[];aim=[];ack=[];roles=[];prop=[v];joints=[d.qpos.copy()];x=[points(e,loc)];images=[];frames=[]
    def shot():
        im=rgb(e);images.append(im);frames.append(len(u))
        return noise(im) if noise else im
    while len(u)<cap:
        a=p.step(v,shot)
        if a is None:break
        steps.append(p.stage);u.append(a);aim.append(p.aim);roles.append(p.role)
        o,r,done,_=e.step(a.tolist());v=feedback(o)
        ack.append([float(r),int(done)]);prop.append(v);joints.append(d.qpos.copy());x.append(points(e,loc))
        if done:break
    meta=dict(success=bool(done),reason='success' if done else p.stop or 'horizon',n=len(u),last=p.stage,role=int(p.role),events=p.evs)
    arrays=dict(stage=np.array(steps),action=u,aim=aim,role=roles,ack=ack,proprio=prop,qpos=joints,truth=x,rgb=images,frame_t=frames)
    return meta,arrays
def save(dest,arr):
    b=io.BytesIO();np.savez(b,**arr);dest.write_bytes(b.getvalue())
class Attempt(Skills):
    def go(self,stage,*args,**kw):
        yield from super().go(stage,*args,**kw)
        if stage=='lift':raise StopAttempt()
    def prefix(self,P,k):
        try:yield from self.perform(P,k)
        except StopAttempt:pass
class StopAttempt(Exception):pass
def collect(a):
    s,i,blk,blocks,n,codes,seed=a
    reg=regs()
    reg.update(json.load(open(OUT/'rank_initial.json'))['reg'])
    base=seed+s*1000000+i*5000
    e=open_scene(s,i,base+blk);rows=[]
    dpath=DATA/JOB;archive=dpath/f'{s}_{i}_{blk}.zip'
    try:
        with zipfile.ZipFile(archive,'w',8,compresslevel=1)as zz:
            for t in range(blk,n,blocks):
                sd=base+t;scale=[0.,.56,1.,1.35][t%4]
                rg=np.random.default_rng(sd+97)
                o=reset_world(e,s,i,sd,scale)
                p=Skills(s,i,reg);p.role=-1;p.plan=p.go('survey',view(s,i,reg),limit=35)
                initial,ar=drive(e,feedback(o),p,36,{})
                P,loc=extract(e,s,i)
                keys=p.want
                for nm in P:
                    P[nm][:2]+=rg.normal(0,[.0003,.001,.002,.004][t%4],2)
                # Start all recovery candidates from an actual failed lift. Forced reach biases are never imitation targets.
                q=Attempt(s,i,reg);key=str(s*10+i);first=reg['best'][key]
                offset=rg.normal(0,1,2);offset*=rg.uniform(.022,.063)/np.linalg.norm(offset)
                P[keys[0]][:2]+=offset
                q.plan=q.prefix(P,first)
                trial,pre=drive(e,ar['proprio'][-1],q,128,loc)
                if q.gap is None or q.gap>.004:continue
                c=Skills(s,i,reg);c.role=-1;c.plan=c.go('reobserve',view(s,i,reg),limit=29)
                read,obs=drive(e,pre['proprio'][-1],c,29,loc)
                v=obs['proprio'][-1];P,loc=extract(e,s,i)
                for nm in P:P[nm][:2]+=rg.normal(0,.002,2)
                for x,a1 in [('prefix',pre),('scan',obs)]:
                    for name,value in a1.items():ar[x+'_'+name]=value
                ar['bias']=offset
                initial['n']+=trial['n']+read['n']
                buf=io.BytesIO();np.savez(buf,**ar)
                zz.writestr(f'{sd}_context.npz',buf.getvalue())
                for k in codes:
                    stem=f'{sd}_{k}';mpath=dpath/(stem+'.json');npath=dpath/(stem+'.npz')
                    pid=os.fork()
                    if not pid:
                        try:
                            a=Skills(s,i,reg);a.plan=a.perform(P,k)
                            res,tr=drive(e,v,a,CAP[s]-initial['n'],loc)
                            gt=tr['truth'];chan=CHANNELS[a.g]
                            res.update(s=s,i=i,seed=sd,case=t,code=k,start=initial['n'],injected=True,prefix=trial['events'],first=first,offset=offset.tolist(),
                                obs={k:P[k].tolist()for k in keys},end={k:gt[-1][chan.index(k)].tolist()for k in keys},file=archive.name,stem=stem)
                            save(npath,tr);mpath.write_text(json.dumps(res));os._exit(0)
                        except BaseException:
                            traceback.print_exc();os._exit(2)
                    if os.waitpid(pid,0)[1]:raise RuntimeError(('worker failed',stem))
                    rows.append(json.loads(mpath.read_text()))
                    zz.write(npath,npath.name);npath.unlink();mpath.unlink()
                if t%max(4,blocks*2)<blocks:print(s,i,t,sum(x['success']for x in rows),len(rows),flush=True)
        return rows
    finally:e.close()
def run(args,poolsize):
    (DATA/JOB).mkdir(exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(poolsize,mp_context=mp.get_context('fork'))as pool:
        for r in pool.map(collect,args):
            rows.extend(r)
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(rows=rows,source=str(SRC),folder=str(DATA/JOB))))
    print('closed',len(rows),sum(r['success']for r in rows),flush=True)
if __name__=='__main__':
    seed,n,k,blocks,nw=map(int,sys.argv[1:6])
    tasks=[(int(t)//10,int(t)%10)for t in sys.argv[6:]] or [(s,i)for s in range(4)for i in range(10)]
    run([(s,i,b,blocks,n,list(range(k)),seed)for b in range(blocks)for s,i in tasks],nw)
