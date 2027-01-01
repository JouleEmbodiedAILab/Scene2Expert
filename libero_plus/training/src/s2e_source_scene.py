"""Original LIBERO simulation and calibration in SI units."""
import os,sys,json,random,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT=Path.cwd()
SRC=ROOT/'source'/'LIBERO'
BDDL=SRC/'libero/libero/bddl_files/libero_object'
TASKS=sorted(BDDL.glob('*.bddl'))
NAMES=[p.stem.split('pick_up_the_')[-1].split('_and_place')[0] for p in TASKS]+['basket']
OUT=ROOT/'out'
JOB=os.environ['SCENE2EXPERT_JOB']
DATA=ROOT/'samples'
EYE='robot0_eye_in_hand'
DOWN=Rot.from_quat([1.,0,0,0])
def env_init(i,seed):
    os.environ.update(PYNPUT_BACKEND='dummy',NUMBA_CACHE_DIR=str(ROOT/'numba'),MPLCONFIGDIR=str(ROOT/'mpl'),LIBERO_CONFIG_PATH=str(ROOT/'source/config'))
    import s2e_software_renderer
    sys.path.insert(0,str(SRC))
    from libero.libero.envs import OffScreenRenderEnv
    np.random.seed(seed)
    random.seed(seed)
    e=OffScreenRenderEnv(bddl_file_name=str(TASKS[i]),camera_heights=128,camera_widths=128,use_camera_obs=False,hard_reset=False)
    e.seed(seed)
    return e
def feedback(o):
    return np.concatenate([o['robot0_eef_pos'],o['robot0_eef_quat'],o['robot0_gripper_qpos']]).copy()
def control(v,target,grip,cap=.78):
    d=(DOWN*Rot.from_quat(v[3:7]).inv()).as_rotvec()
    return np.r_[np.clip((np.asarray(target)-v[:3])*26,-cap,cap),np.clip(3*d,-.55,.55),grip]
def settle(e):
    o=e.reset()
    for _ in range(10):o=e.step([0.]*6+[-1.])[0]
    return o
def observe(e,o,pos):
    for k in range(33):
        v=feedback(o)
        if k>3 and np.linalg.norm(v[:3]-pos)<.004 and abs(v[3])>.999:break
        o=e.step(control(v,pos,-1.).tolist())[0]
    return o
def ids(e):
    m=e.sim.model
    roots={}
    for k in range(m.njnt):
        if m.jnt_type[k]!=0:continue
        nm=m.joint_id2name(k).split('_joint')[0]
        if not nm.endswith('_1'):continue
        j=NAMES.index(nm[:-2])
        roots[j]=(int(m.jnt_qposadr[k]),int(m.jnt_bodyid[k]))
    return roots
def place(e,roots,base,rng,mode):
    d=e.sim.data
    d.qpos[:]=base
    mobile=[idx for idx in roots if idx!=10]
    anchors=np.array([base[h:h+2] for idx,(h,b) in roots.items() if idx!=10])
    if mode>1:rng.shuffle(anchors)
    for q,idx in zip(anchors,mobile):
        h,b=roots[idx]
        amp=[0.,.024,.030,.047][mode]
        for rep in range(18):
            point=q+rng.uniform(-amp,amp,2)
            if np.min(np.linalg.norm(anchors-point,axis=1)[np.linalg.norm(anchors-q,axis=1)>.0001],initial=1)>.110:break
        d.qpos[h:h+2]=point
        q[:]=point
        if mode>0:
            r0=Rot.from_quat(np.roll(base[h+3:h+7],-1))
            d.qpos[h+3:h+7]=np.roll((Rot.from_euler('z',rng.uniform(-.19,.19))*r0).as_quat(),1)
    h,_=roots[10]
    if mode>0:d.qpos[h:h+2]+=rng.uniform([-.090,-.032],[.090,.050])
    d.qvel[:]=0.
    e.sim.forward()
def labels(e,roots):
    d=e.sim.data
    x=np.full((11,3),np.nan)
    for i,(h,b) in roots.items():x[i]=d.body_xpos[b]
    return x
def camera(e):
    k=e.sim.model.camera_name2id(EYE);d=e.sim.data
    return d.cam_xpos[k].copy(),d.cam_xmat[k].reshape(3,3).copy(),float(e.sim.model.cam_fovy[k])
def rgb(e):
    return e.sim.render(height=128,width=128,camera_name=EYE)[:,:,:3].copy()
if __name__=='__main__':
    print(SRC.exists(),BDDL.exists(),NAMES,flush=True)
    e=env_init(0,931000)
    try:
        o=settle(e);roots=ids(e)
        print('roots',roots,'start',feedback(o),'labels',labels(e,roots))
        samples=[]
        for p in [[-.11,-.12,.46],[-.09,.15,.46],[-.15,.01,.37]]:
            o=observe(e,o,np.array(p));v=feedback(o);T=Rot.from_quat(v[3:7]).as_matrix()
            u,M,f=camera(e)
            print('survey',np.round(v,4),'cam_pos',np.round(u,3),'offset',np.round((u-v[:3])@T,4),'axis',np.round(T.T@M,3),'fov',f)
            samples.append(rgb(e))
        import cv2
        cv2.imwrite(str(OUT/(JOB+'.png')),np.concatenate(samples,axis=1)[:,:,::-1])
    finally:e.close()
