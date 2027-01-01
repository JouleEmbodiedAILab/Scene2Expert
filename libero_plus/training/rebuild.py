"""Regenerate simulation data and train the Scene2Expert controller from original LIBERO."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / 'plan.json').read_text())
STAGES = list(dict.fromkeys(j['stage'] for j in PLAN))


def setup(work, source):
    if not (source / 'libero/libero/bddl_files/libero_10').is_dir():
        raise SystemExit("Point --libero to the original LIBERO repository")
    code = source / 'libero/libero'
    for name in ('out', 'samples', 'source/config', 'datasets', 'logs'):
        (work / name).mkdir(parents=True, exist_ok=True)
    link = work / 'source/LIBERO'
    if not link.exists():
        link.symlink_to(source, target_is_directory=True)
    elif link.resolve() != source:
        raise SystemExit("Workspace already bound to a different source checkout")
    cfg = dict(benchmark_root=code, bddl_files=code/'bddl_files', assets=code/'assets',
               datasets=work/'datasets', init_states=code/'init_files')
    (work/'source/config/config.yaml').write_text(json.dumps({k:str(v) for k,v in cfg.items()}))


def run_job(job, args):
    work = args.work
    name = job['job']
    kind = 'npz' if job['stage']=='labels' else 'json'
    record = work/'out'/f'{name}.{kind}'
    marker = work/'logs'/f'{name}.complete'
    if args.resume and marker.exists() and record.exists():
        print('completed', name, flush=True)
        return
    if record.exists():
        raise SystemExit(f'Existing output for {name}. Use a fresh workspace or --resume with completed jobs.')
    device = str(args.gpu) if job['gpu'] else '-1'
    env = dict(os.environ, SCENE2EXPERT_JOB=name, SCENE2EXPERT_GPU=device, PYTHONHASHSEED='0',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES=device if job['gpu'] else '',
               LIBERO_CONFIG_PATH=str(work/'source/config'), PYNPUT_BACKEND='dummy',
               PYTHONPATH='', PYTHONNOUSERSITE='1')
    exe = args.gpu_python if job['gpu'] else sys.executable
    command = [exe, '-Bu', str(HERE/'src'/job['script']), *job['args']]
    print(job['stage'], name, flush=True)
    with (work/'logs'/f'{name}.log').open('a') as log:
        subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not record.is_file():
        raise RuntimeError(f'{name} exited without {record.name}')
    marker.touch()


def export(work):
    out = work / 'out'
    def get(key):
        return json.loads((out/(key+'.json')).read_bytes())
    model = get('assembled_controller')['reg']
    model.update(height={v['item']:v['h'] for v in get('grip_heights')['config']},
                 rim=list(get('rim_grasps')['selected'].values()), code='policy', mode='repair')
    target=work/'rebuilt'
    target.mkdir(exist_ok=False)
    src=HERE.parent
    for f in ('run.py','summarize.py'):
        shutil.copyfile(src/f,target/f)
    selection=src/'results'/'first_batch.json'
    if selection.is_file():
        (target/'results').mkdir(exist_ok=True)
        shutil.copyfile(selection,target/'results'/'first_batch.json')
    ctrl=target/'controller'
    ctrl.mkdir()
    for f in (src/'controller').glob('*.py'):
        shutil.copyfile(f,ctrl/f.name)
    shutil.copyfile(src/'controller/registry.json',ctrl/'registry.json')
    (ctrl/'model.json').write_text(json.dumps(model))
    for k in model['eyes']:
        shutil.copyfile(out/(k+'.pt'),ctrl/(k+'.pt'))
    print('New controller:',target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path)
    p.add_argument('--libero',type=Path,help='Original LIBERO checkout')
    p.add_argument('--gpu-python',default=sys.executable,help='Absolute path to Python with CUDA torch')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--plan',action='store_true',help='List training jobs and exit')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stage',choices=STAGES+['all','export'],default='all')
    a=p.parse_args()
    jobs=[r for r in PLAN if a.stage in ('all',r['stage'])]
    if a.plan:
        for r in jobs:
            print(r['stage'],r['job'],r['script'],*r['args'])
        return
    if a.work is None or a.libero is None:
        p.error('--work and --libero are required to execute the pipeline')
    a.work=a.work.resolve()
    setup(a.work,a.libero.resolve())
    for r in jobs:
        run_job(r,a)
    if a.stage in ('export','all'):
        export(a.work)


if __name__=='__main__':
    main()
