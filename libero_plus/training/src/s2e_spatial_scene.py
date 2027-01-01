"""Source Spatial geometry exploration and generation in original simulation."""
import s2e_source_scene as env
from s2e_source_scene import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, re
env.TASKS=TASKS=sorted((BDDL.parent/'libero_spatial').glob('*.bddl'))
def lang(i):
    return re.search(r'\(:language\s+([^()]+)\)',TASKS[i].read_text()).group(1).strip()
def roots(e):
    m=e.sim.model
    return {m.joint_id2name(k).split('_joint')[0]:(int(m.jnt_qposadr[k]),int(m.jnt_bodyid[k])) for k in range(m.njnt) if m.jnt_type[k]==0}
def probe(i):
    e=env_init(i,14181110+i);a=[]
    try:
        o=settle(e);d=e.sim.data;m=e.sim.model
        free=roots(e)
        b={x:[h,k,d.body_xpos[k].tolist()] for x,(h,k) in free.items()}
        shapes={}
        for x in ('akita_black_bowl_1','plate_1'):
            if x not in free:continue
            k=free[x][1]
            shapes[x]=[(int(m.geom_type[j]),m.geom_pos[j].tolist(),m.geom_size[j].tolist()) for j in range(m.ngeom) if m.geom_bodyid[j]==k and m.geom_contype[j]!=0]
        fixtures={m.body_id2name(k):[int(m.body_parentid[k]),d.body_xpos[k].tolist()] for k in range(m.nbody) if ('cabinet' in str(m.body_id2name(k)) or 'stove' in str(m.body_id2name(k)))}
        initial=feedback(o).tolist()
        images=[]
        for p in [[-.1,.0,1.34],[.015,-.135,1.315],[-.055,.13,1.32]]:
            o=observe(e,o,np.asarray(p))
            c,R,f=camera(e)
            xyz=np.array([v[2] for v in b.values()]);q=(xyz-c)@R
            uv=63.5+64/np.tan(np.deg2rad(f*.5))*q[:,:2]/(-q[:,2:])
            a.append([feedback(o).tolist(),c.tolist(),dict(zip(b,uv.tolist()))]);images.append(rgb(e))
        return dict(task=lang(i),start=initial,free=b,fixture=fixtures,shapes=shapes,views=a),np.concatenate(images,axis=1)
    finally:e.close()
if __name__=='__main__':
    with ProcessPoolExecutor(10,mp_context=mp.get_context('fork'))as pool:r=list(pool.map(probe,range(10)))
    import cv2
    cv2.imwrite(str(OUT/(JOB+'.png')),np.concatenate([x[1] for x in r])[:,:,::-1])
    (OUT/(JOB+'.json')).write_text(json.dumps([x[0]for x in r]))
    print(len(r))
