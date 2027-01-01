"""Generate source scenes with supports derived from original BDDL. No policy imports."""
from s2e_spatial_scene import *
VIEWS=[[-.096,.024,1.35],[.018,-.090,1.365],[-.156,.133,1.289]]
def draw(e,i,seed,spread=0.):
    random.seed(seed);np.random.seed(seed);e.seed(seed)
    o=e.reset();e.sim.forward();m=e.sim.model;d=e.sim.data;r=roots(e)
    rng=np.random.default_rng(seed+813)
    txt=TASKS[i].read_text()
    # Place fixture-supported objects relative to live fixture frames, allowing gravity to settle.
    for a,typ,support,base,delta in re.findall(r'\((On|In) (akita_black_bowl_[12]) ((flat_stove_1|wooden_cabinet_1)_(cook_region|top_side|top_region))\)',txt):
        h,b=r[typ]
        dest={'cook_region':'flat_stove_1_burner_plate','top_region':'wooden_cabinet_1_cabinet_top','top_side':'wooden_cabinet_1_base'}[delta]
        xyz=d.body_xpos[m.body_name2id(dest)].copy()
        d.qpos[h:h+3]=xyz+np.r_[rng.uniform(-.012,.012,2),dict(top_side=.268,top_region=.199,cook_region=.072)[delta]]
        d.qpos[h+3:h+7]=[1.,0.,0.,0.]
    if spread:shift(e,i,r,rng,spread)
    # Record the draw before free-body settling.
    anchors=np.array([d.qpos[r[k][0]:r[k][0]+3] for k in ['akita_black_bowl_1','plate_1']])
    d.qvel[:]=0;e.sim.forward()
    for _ in range(28):o=e.step([0.]*6+[-1.])[0]
    return o,anchors,pair(e,r)
def init(e,i,seed,spread=0.,audit=None):
    # Re-sample only physically unstable initial worlds. No predictions or policy rollouts.
    for j in range(16):
        real=seed+j*900011
        o,a,b=draw(e,i,real,spread)
        ok=bool(np.linalg.norm(a[:,:2]-b[:,:2],axis=1).max()<.052 and
                b[:,2].min()>.875 and b[:,2].max()<1.25)
        if audit is not None:audit.append(dict(seed=real,initial=a.tolist(),settled=b.tolist(),stable=ok))
        if ok:return o
    raise RuntimeError(('unstable source placement',i,seed,a,b))
def shift(e,i,r,rg,size):
    m=e.sim.model;d=e.sim.data
    offset=rg.uniform([-.048,-.061],[.048,.036])*size
    for nm in ('wooden_cabinet_1_main','flat_stove_1_main'):
        m.body_pos[m.body_name2id(nm),:2]+=offset
    jit={k:rg.uniform(-.016,.016,2)*size for k in r}
    jit['plate_1']*=1.95
    for obj,obj2 in re.findall(r'\(On (akita_black_bowl_[12]) (cookies_1|glazed_rim_porcelain_ramekin_1)\)',TASKS[i].read_text()):
        jit[obj]=jit[obj2]+rg.uniform(-.003,.003,2)
    for k,(h,_) in r.items():d.qpos[h:h+2]+=offset+jit[k]
def pair(e,r):
    return np.array([e.sim.data.body_xpos[r[n][1]] for n in ['akita_black_bowl_1','plate_1']])
def per_task(conf):
    i,part,n,paired=conf;seed=2866010+3833*i+500001*part
    e=env_init(i,seed)
    try:
        d=e.sim.data;m=e.sim.model;r=roots(e)
        o=init(e,i,seed);poses=[]
        for xyz in VIEWS:
            o=observe(e,o,np.asarray(xyz));poses.append(d.qpos[:7].copy())
        rg=np.random.default_rng(seed+417);orig=np.random.default_rng(seed+12)
        l0=m.light_diffuse.copy();l1=m.light_ambient.copy()
        names=[lang(t) for t in range(10)]+['plate']
        rows=[[],[]];parents=[];audit=[]
        for t in range(n):
            if t%50==0:
                s=seed+101+t
                m.light_diffuse[:]=l0;m.light_ambient[:]=l1
                init(e,i,s,audit=audit);q=d.qpos.copy();fixture=m.body_pos.copy()
                parents.append(pair(e,r).tolist())
            view=int(orig.choice(3,p=[.48,.30,.22]));robot=poses[view]+orig.normal(0,.009,7)
            for a in ([0,1] if paired else [1]):
                m.body_pos[:]=fixture;d.qpos[:]=q;d.qvel[:]=0
                m.light_diffuse[:]=l0;m.light_ambient[:]=l1;d.qpos[:7]=robot
                mode=0
                if a and rg.random()<.88:
                    mode=1;shift(e,i,r,rg,rg.uniform(.2,1.25))
                    d.qpos[:7]+=rg.normal(0,rg.uniform(.004,.065),7)
                    m.light_diffuse[:]=l0*rg.uniform(.56,1.4)*rg.uniform(.82,1.18,3)
                    m.light_ambient[:]=l1*rg.uniform(.52,1.4)
                e.sim.forward()
                xyz=np.full((11,3),np.nan)
                xyz[[i,10]]=pair(e,r)
                c,R,f=camera(e);v=(xyz-c)@R
                uv=63.5+64/np.tan(np.deg2rad(f*.5))*v[:,:2]/(-v[:,2:])
                rows[a].append((rgb(e),xyz,uv,c,R,d.qpos.copy(),mode,view,s,m.body_pos[[m.body_name2id(x) for x in ['wooden_cabinet_1_main','flat_stove_1_main']]].copy()))
            if (t+1)%450==0 and i==0:print(i,part,t+1,flush=True)
        res=[]
        for j,kind in enumerate(['Plain','Mixed']):
            if not rows[j]:continue
            path=DATA/(JOB+kind+'_'+str(i)+'_'+str(part)+'.npz')
            np.savez(path,**dict(zip('rgb xyz uv center matrix qpos mode view reset fixture'.split(),map(np.stack,zip(*rows[j])))))
            res.append([path.name,i,int(part==2),seed,n,TASKS[i].name,parents,audit])
        print(i,part,'median',np.round(np.median(parents,axis=0)[0],4),flush=True)
        return res
    finally:e.close()
if __name__=='__main__':
    n,v,nw,paired=map(int,sys.argv[1:])
    DATA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(nw,mp_context=mp.get_context('fork'))as pool:
        res=list(pool.map(per_task,[(i,s,num,paired)for s,num in enumerate([n,n,v])for i in range(10)]))
    for j,arm in enumerate(['Plain','Mixed'] if paired else ['Mixed']):
        rows=[r[j] for r in res]
        (OUT/(JOB+arm+'.json')).write_text(json.dumps(dict(rows=rows,names=[lang(t) for t in range(10)]+['plate'],source=str(SRC),entry=Path(__file__).name,views=sum(r[4]for r in rows))))
    print('complete',flush=True)
