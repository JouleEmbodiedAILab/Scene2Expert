"""Original scene inventory for source training, in SI units."""
import s2e_source_scene as env
from s2e_source_scene import *
import multiprocessing as mp,re
from concurrent.futures import ProcessPoolExecutor
def paths(s):return sorted((BDDL.parent/s).glob('*.bddl'))
SUITES=['libero_object','libero_spatial','libero_goal','libero_10']
def open_scene(s,i,seed):
    env.TASKS=paths(SUITES[s]);return env.env_init(i,seed)
def lang(s,i):return re.search(r'\(:language\s+([^()]+)\)',paths(SUITES[s])[i].read_text()).group(1).strip()
def probe(t):
    s,i=t;seed=6019000+s*1000+i
    e=open_scene(s,i,seed)
    try:
        m=e.sim.model;d=e.sim.data;o=settle(e)
        arr=[]
        for x in range(4):
            if x:o=settle(e)
            arr.append({str(m.body_id2name(k)):np.r_[d.body_xpos[k],d.body_xquat[k]].round(6).tolist()for k in range(m.nbody) if not str(m.body_id2name(k)).startswith(('robot','gripper','mount'))})
        ids={m.joint_id2name(k):[int(m.jnt_type[k]),int(m.jnt_qposadr[k]),m.jnt_range[k].tolist(),d.xaxis[k].tolist(),d.xanchor[k].tolist()]for k in range(9,m.njnt)}
        geo=[]
        for k in range(m.ngeom):
            j=m.geom_bodyid[k];b=str(m.body_id2name(j))
            if b.startswith(('robot','gripper','mount','world')):continue
            geo.append([b,str(m.geom_id2name(k)),int(m.geom_contype[k]),int(m.geom_type[k]),d.geom_xpos[k].round(5).tolist(),m.geom_size[k].round(5).tolist(),d.geom_xmat[k].round(5).tolist()])
        sites={str(m.site_id2name(j)):d.site_xpos[j].tolist()for j in range(m.nsite) if not str(m.site_id2name(j)).startswith(('robot','gripper','mount'))}
        init=feedback(o)
        o=observe(e,o,np.array([-.095,.0,1.345]))
        im=rgb(e);front=e.sim.render(height=128,width=128,camera_name='agentview')[:,:,:3].copy()
        return dict(s=s,i=i,key=lang(s,i),init=init.tolist(),pose=feedback(o).tolist(),bodies=arr,joints=ids,geoms=geo,sites=sites),np.concatenate([im,front],1)
    finally:e.close()
if __name__=='__main__':
    with ProcessPoolExecutor(14,mp_context=mp.get_context('fork'))as pool:r=list(pool.map(probe,[(s,i)for s in (2,3)for i in range(10)]))
    import cv2
    cv2.imwrite(str(OUT/(JOB+'.png')),np.concatenate([np.concatenate([x[1]for x in r[t:t+10]])for t in [0,10]],1)[:,:,::-1])
    (OUT/(JOB+'.json')).write_text(json.dumps([x[0] for x in r]))
    print(len(r),len(os.sched_getaffinity(0)),flush=True)
