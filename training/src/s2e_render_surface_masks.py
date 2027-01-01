"""Full wrist labels under combinatorial source perturbations."""
from s2e_scene_catalog import *
from s2e_surface_masks import mask
from s2e_visual_groups import *
import s2e_placement as sp
def refs(e,g,i):
    m=e.sim.model;loc={}
    for c,n in enumerate(CHANNELS[g]):
        if g==1 and c not in (i,10):continue
        if g==1 and c==i:n='akita_black_bowl'
        key=n+('_main' if n.endswith('_2') else '_1_main')
        if n in ('top_handle','mid_handle','low_handle'):
            base,typ={'top_handle':('wooden','top'),'mid_handle':('wooden','middle'),'low_handle':('white','bottom')}[n]
            key=base+'_cabinet_1_cabinet_'+typ
            if key in m.body_names:
                b=m.body_name2id(key);ge=[h for h in range(m.ngeom)if m.geom_bodyid[h]==b and m.geom_contype[h]]
                if len(ge)>=3:loc[c]=('geom',ge[-3],0)
            continue
        if n=='switch':key='flat_stove_1_button'
        if n=='burner':key='flat_stove_1_burner_plate'
        if key in m.body_names:
            dz={'wooden_cabinet':.222,'white_cabinet':.222,'wine_rack':.202,'microwave':.195,'desk_caddy':.092,'switch':.022,'white_yellow_mug':.047,'porcelain_mug':.047,'red_coffee_mug':.047,'black_book':.069,'wine_bottle':.088}.get(n,0.)
            loc[c]=('body',m.body_name2id(key),dz)
    return loc
def points(e,loc):
    d=e.sim.data;xyz=np.full((11,3),np.nan)
    for j,(typ,k,dz)in loc.items():
        xyz[j]=d.geom_xpos[k] if typ=='geom'else d.body_xpos[k]
        xyz[j,2]+=dz
    return xyz
def perturb(e,r,rg,amp,angular=.36):
    d=e.sim.data;m=e.sim.model
    for n,(h,b)in r.items():
        dx=rg.uniform(-1,1,2)*amp
        d.qpos[h:h+2]+=dx
        q=Rot.from_quat(np.roll(d.qpos[h+3:h+7],-1))
        d.qpos[h+3:h+7]=np.roll((Rot.from_euler('z',rg.uniform(-angular,angular))*q).as_quat(),1)
    for j in range(m.nbody):
        n=str(m.body_id2name(j))
        if m.body_parentid[j]==0 and n.endswith('_1_main')and n[:-5] not in r:
            m.body_pos[j,:2]+=rg.uniform(-1,1,2)*min(amp,.048)
def generate(cfg):
    s,i,blk,n,split=cfg;g=group(s,i)
    seed=341200000+s*5000000+i*100000+blk*4011+split*3000000
    e=open_scene(s,i,seed)
    try:
        rg=np.random.default_rng(seed+117);m=e.sim.model;d=e.sim.data
        r=sp.roots(e);loc=refs(e,g,i)
        if not loc:raise RuntimeError((s,i,m.body_names))
        ro=ids(e)if not s else None
        o=settle(e);poses=[]
        for v in VIEWS[g]:
            o=observe(e,o,np.array(v));poses.append(d.qpos[:7].copy())
        l=m.light_diffuse.copy();a=m.light_ambient.copy();lt=m.light_pos.copy()
        mt=m.mat_rgba.copy();data=[]
        for t in range(n):
            if t%64==0:
                pseed=seed+91+t
                if s==1:sp.init(e,i,pseed)
                else:
                    random.seed(pseed);np.random.seed(pseed);e.seed(pseed);settle(e)
                q0=d.qpos.copy();f=m.body_pos.copy()
            d.qpos[:]=q0;m.body_pos[:]=f;d.qvel[:]=0
            v=int(rg.choice(3,p=[.54,.23,.23]))
            intensity=rg.choice([0.,.4,.85,1.35],p=[.1,.16,.39,.35])
            if intensity:
                if g==0:
                    place(e,ro,q0,rg,int(rg.choice([1,2,3],p=[.1,.35,.55])))
                    if rg.random()<.18:
                        for h,_ in r.values():d.qpos[h+1]*=-1
                    if rg.random()<.45:perturb(e,r,rg,.012,.44)
                elif g==1:
                    sp.shift(e,i,r,rg,intensity)
                    for k,(h,b)in r.items():
                        if 'bowl' in k and d.qpos[h+2]<.91:d.qpos[h:h+2]+=rg.uniform(-.017,.017,2)
                else:
                    perturb(e,r,rg,intensity*rg.uniform(.025,.085),intensity*.38)
                    if rg.random()<.37:
                        for j in range(9,m.njnt):
                            if m.jnt_type[j] in (2,3) and rg.random()<.55:d.qpos[m.jnt_qposadr[j]]=rg.uniform(*m.jnt_range[j])
            if g==4 and rg.random()<.35:
                # Include later snapshots with a package already in a receiver, or shifted by a failed interaction.
                k=int(rg.choice([j for j in loc if j!=10]))
                nm=CHANNELS[g][k]+'_1'
                if nm in r:
                    h=r[nm][0]
                    if rg.random()<.60 and 'basket_1' in r:
                        rest=r['basket_1'][0];d.qpos[h:h+2]=d.qpos[rest:rest+2]+rg.uniform(-.04,.04,2)
                        d.qpos[h+2]+=rg.uniform(.022,.07)
                    else:d.qpos[h:h+2]+=rg.uniform(-.07,.07,2)
            d.qpos[:7]=poses[v]+rg.normal(0,.006+intensity*rg.uniform(.003,.052),7)
            m.light_diffuse[:]=l*rg.uniform(.50,1.5)*rg.uniform(.73,1.3,3)
            m.light_ambient[:]=a*rg.uniform(.4,1.6)
            m.light_pos[:]=lt+rg.uniform(-.22,.22,lt.shape)*intensity
            m.mat_rgba[:]=mt
            if rg.random()<.55:m.mat_rgba[:,:3]*=rg.uniform(.6,1.,mt[:,:3].shape)
            e.sim.forward()
            xyz=points(e,loc);c,R,fov=camera(e);q=(xyz-c)@R
            uv=63.5+64/np.tan(np.deg2rad(fov*.5))*q[:,:2]/(-q[:,2:])
            data.append((rgb(e),xyz,uv,c,R,d.qpos.copy(),intensity,v,pseed,mask(e)))
        p=DATA/f'{JOB}_{g}_{i}_{blk}_{split}.npz'
        np.savez(p,**dict(zip('rgb xyz uv center matrix qpos mode view reset surface'.split(),map(np.stack,zip(*data)))))
        print('ready',g,i,blk,n,sorted(loc),flush=True)
        return [p.name,i,split,seed,n,lang(s,i)]
    finally:e.close()
if __name__=='__main__':
    g,n,blocks,workers=map(int,sys.argv[1:])
    ix=[(s,i)for s in range(4)for i in range(10)if group(s,i)==g]
    todo=[(s,i,b,n,0)for b in range(blocks)for s,i in ix]+[(s,i,0,min(n,320),1)for s,i in ix]
    DATA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'))as pool:r=list(pool.map(generate,todo))
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(names=CHANNELS[g],rows=r,source=str(SRC),total=sum(k[4]for k in r))))
    print('rendered',g,len(r),sum(k[4]for k in r),flush=True)
