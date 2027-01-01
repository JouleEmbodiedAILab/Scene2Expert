"""Evaluate Scene2Expert in the native LIBERO-Plus simulator."""
import argparse
import collections
from pathlib import Path
import json
import os
import random
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent / 'controller'
sys.path.insert(0, str(HERE))
REG = json.loads((HERE/'registry.json').read_text())
REVISION = "4976dc30028e805ff8094b55501d532c48fec182"
SEED, WARM, SIZE = 0, 10, 128


def atomic(path, data):
    def encode(x):
        return x.tolist() if hasattr(x,'tolist') else str(x)
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(data,default=encode,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def setup(a, device):
    import importlib.metadata as md
    global np, torch, Scene2Expert, Frame, benchmark, OffScreenRenderEnv, META, GL, CODE
    os.environ.update(PYOPENGL_PLATFORM='egl', MUJOCO_GL='egl', PYNPUT_BACKEND='dummy',
                      MUJOCO_EGL_DEVICE_ID=str(device), CUDA_VISIBLE_DEVICES=str(device),
                      CUDA_DEVICE_ORDER='PCI_BUS_ID', LP_NUM_THREADS='1')
    root = a.libero_root.resolve()
    CODE = root/'libero/libero'
    os.environ['LIBERO_CONFIG_PATH'] = str(a.output/'config')
    sys.path.insert(0,str(root))
    import numpy as np
    import torch
    import cv2
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from OpenGL import GL
    from scene2expert import Scene2Expert, Frame
    META=json.loads((CODE/'benchmark/task_classification.json').read_text())
    versions={}
    for k in ('numpy','scipy','torch','opencv-python','opencv-python-headless','libero','bddl',
              'robosuite','mujoco','PyOpenGL','gym','numba','Pillow','Wand','scikit-image',
              'h5py','robomimic','PyYAML','imageio','easydict','glfw'):
        try: versions[k]=md.version(k)
        except md.PackageNotFoundError: pass
    return dict(python=sys.version,versions=versions,registry_module=str(Path(benchmark.__file__).relative_to(root)))


def episode(suite, idx, bench, out, gpu, info):
    desc=REG[suite]
    task=bench.get_task(idx)
    meta=META[desc['registry']][idx]
    bddl=CODE/'bddl_files'/task.problem_folder/task.bddl_file
    start=time.monotonic()
    row=dict(suite=suite,id=idx+1,task=task.name,instruction=task.language,category=meta['category'],
             bddl=str(bddl.relative_to(CODE)),initial_file=task.init_states_file,
             seed=SEED,state_index=0,warm=WARM,limit=desc['cap'],resolution=SIZE,gpu=gpu,
             success=False,stop='exception',status='error',steps=0,constructor_retries=0)
    env=None
    try:
        np.random.seed(SEED)
        random.seed(SEED)
        torch.manual_seed(SEED)
        for attempt in range(3):
            try:
                env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=SIZE,
                    camera_widths=SIZE,hard_reset=True,render_gpu_device_id=gpu)
                break
            except Exception as ex:
                if type(ex).__name__!='RandomizationError' or attempt>=2:raise
                row['constructor_retries']+=1
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,
                type(np.dtype('float64')),type(np.dtype('float32')),np.core.multiarray.scalar]):
            initial=bench.get_task_init_states(idx)[0]
        env.seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)
        env.reset()
        obs=env.set_init_state(initial)
        row['renderer']=GL.glGetString(GL.GL_RENDERER).decode()
        row['reset_seconds']=round(time.monotonic()-start,4)
        policy=Scene2Expert(suite,task.language)
        row['route']=policy.route
        states=[]; targets=[]; chunks=[]; stages=[]; feedback=[]; reads=[]; pictures=[]; times=[]
        done=False
        for t in range(-WARM,desc['cap']+1):
            frame=Frame(obs)
            states.append(frame.vec())
            goal=None
            if done or t==desc['cap']:
                result=None
            elif t<0:
                result=(None,np.tile([0.,0.,0.,0.,0.,0.,-1.],(1,1)))
            else:
                result=policy.step(frame,t)
            reads.append(frame.read_mask)
            if any(frame.read_mask) or t in (-WARM,0) or result is None:
                pictures.append(np.stack([frame.sensor.front,frame.sensor.wrist]))
                times.append(t)
            if result is None:break
            goal,chunk=result
            action=chunk[0]
            if action.shape!=(7,) or not np.isfinite(action).all() or abs(action).max()>1:
                raise ValueError("Invalid normalized action")
            targets.append(goal.vector() if goal is not None else np.r_[np.full(7,np.nan),-1.,.9,1.,.6])
            chunks.append(chunk.copy())
            stages.append(goal.stage if goal is not None else 'settle')
            # Exactly one public environment step per submitted action, including settling.
            obs,reward,done,_=env.step(action.tolist())
            feedback.append([float(reward),float(done)])
            row['steps']=max(0,len(feedback)-WARM)
        stop=('environment' if done else 'horizon' if t==desc['cap'] else
              'no_instruction' if policy.route is None else 'plan_end')
        buf=out.with_suffix('.temp')
        with buf.open('wb') as f:
            np.savez(f,initial=initial,proprio=states,goal=targets,chunks=chunks,
                     action=np.asarray(chunks)[:,0],stage=stages,feedback=feedback,
                     reads=reads,frame_t=times,rgb=pictures)
        buf.replace(out.with_suffix('.npz'))
        row.update(status='ok' if policy.route is not None else 'unrouted',success=bool(done),
                   stop=stop,total_steps=len(feedback),frame_t=times,
                   failure=getattr(policy.policy,'failure_reason',None),
                   events=getattr(policy.policy,'evs',[]),detail=getattr(policy.policy,'extra',{}),vision=getattr(policy.policy,'db',[]),skill=getattr(policy.policy,'i',None),stop_detail=getattr(policy.policy,'stop',None))
    except Exception:
        row['error']=traceback.format_exc()[-2000:]
    finally:
        if env is not None:
            try: env.close()
            except Exception as exc: row['close_error']=str(exc)
    row['seconds']=round(time.monotonic()-start,4)
    atomic(out,row)
    if row['status']=='error': print(suite,idx+1,row['error'],flush=True)


def worker(a,gpu,n):
    import fcntl
    info=setup(a,gpu)
    if n==0:atomic(a.output/'runtime.json',info)
    cache={}
    todo=jobs(a)
    todo=todo[n::a.workers*len(a.devices)]+todo
    calls=0
    for suite,idx in todo:
        f=a.output/suite/f'{idx+1:04d}.json'
        if f.exists():continue
        with f.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if f.exists():continue
            if suite not in cache:
                cache[suite]=benchmark.get_benchmark_dict()[REG[suite]['registry']]()
            episode(suite,idx,cache[suite],f,gpu,info)
            calls+=1
            if calls>=a.recycle:return 33
    return 0


def jobs(a):
    if a.first_batch:
        batch=json.loads((HERE.parent/'results'/'first_batch.json').read_text())
        return [(s,i) for s,i in batch if s in a.suite and (a.id is None or i+1 == a.id)]

    # Shuffle the complete registry exactly as in the reported run, then filter.
    population=[(s,i) for s,rec in REG.items() for i in range(rec['count'])]
    random.Random(4813711).shuffle(population)
    return [(s,i) for s,i in population if s in a.suite and (a.id is None or i+1 == a.id)]

def launch(a):
    import subprocess
    base=a.output
    for d in ['config','logs','datasets']+a.suite:(base/d).mkdir(parents=True,exist_ok=True)
    code=a.libero_root.resolve()/'libero/libero'
    config=dict(benchmark_root=str(code),bddl_files=str(code/'bddl_files'),assets=str(code/'assets'),
                datasets=str(base/'datasets'),init_states=str(code/'init_files'))
    atomic(base/'config/config.yaml',config)
    atomic(base/'protocol.json',dict(source_revision=REVISION,registry=REG,seed=SEED,warm=WARM,
           state_index=0,cameras=['agentview','robot0_eye_in_hand'],size=SIZE,success="native done",
           devices=a.devices,workers_per_device=a.workers,suites=a.suite,single=a.id))
    pending=set(jobs(a))
    successes=collections.Counter()
    count=collections.Counter()
    errors=[]
    def progress():
        for s,i in list(pending):
            p=base/s/f'{i+1:04d}.json'
            if not p.is_file():continue
            row=json.loads(p.read_text(encoding='utf-8'))
            count[s]+=1
            successes[s]+=int(row['success'])
            if row['status']=='error':errors.append([s,i+1])
            pending.remove((s,i))
        x=dict(done=sum(count.values()),counts=count,successes=successes,errors=errors,remaining=len(pending))
        atomic(base/'progress.json',x)
        print(json.dumps(x),flush=True)
    def spawn(n):
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 OMP_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
        with (base/'logs'/f'worker{n}.log').open('ab')as log:
            return subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:],
                '--child',str(n)],stdout=log,stderr=subprocess.STDOUT,env=env)
    progress()
    if not pending:return int(bool(errors))
    workers={}
    for n in range(min(len(pending),len(a.devices)*a.workers)):
        workers[n]=spawn(n)
        time.sleep(.28)
    try:
        while workers:
            time.sleep(6)
            progress()
            for n,p in list(workers.items()):
                rc=p.poll()
                if rc is None:continue
                if rc==33 and pending:workers[n]=spawn(n)
                elif rc in (0,33):del workers[n]
                else:
                    print('worker exit',n,rc,(base/'logs'/f'worker{n}.log').read_text(errors='replace')[-1000:],flush=True)
                    del workers[n]
            if len(errors)>=max(4,len(workers)) and not sum(successes.values()):break
    finally:
        for p in workers.values():
            if p.poll() is None:p.terminate()
        for p in workers.values():p.wait()
    progress()
    return int(bool(errors or pending))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--libero-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/native'))
    p.add_argument('--suite',nargs='+',choices=list(REG),default=list(REG))
    p.add_argument('--id',type=int,help='one-based index in the selected suite')
    p.add_argument('--devices',type=lambda v:list(map(int,v.split(','))),default=[0])
    p.add_argument('--workers',type=int,default=1,help='processes per GPU')
    p.add_argument('--recycle',type=int,default=65)
    p.add_argument('--first-batch',action='store_true',help='Evaluate the recorded first 560 variants before resuming with the full registry')
    p.add_argument('--child',type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    a.output=a.output.resolve()
    if not a.devices or len(set(a.devices))!=len(a.devices) or min(a.devices)<0 or min(a.recycle,a.workers)<1:
        p.error('Use distinct nonnegative EGL ordinals and positive worker and recycle counts.')
    if not (a.libero_root/'libero/libero/benchmark/task_classification.json').is_file():
        p.error('Expected the root of the external LIBERO-Plus checkout. See INSTALL.md.')
    if a.id is not None and (len(a.suite)!=1 or not 1<=a.id<=REG[a.suite[0]]['count']):
        p.error('Specify one suite and a valid 1-based variant ID.')
    if a.child is None:sys.exit(launch(a))
    sys.exit(worker(a,a.devices[a.child%len(a.devices)],a.child))
