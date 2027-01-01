"""Run the 60-job Scene2Expert recipe with concurrent CPU simulation and GPU fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import queue
from types import SimpleNamespace
from datetime import datetime, timezone
import sys

from rebuild import PLAN, export, run_job, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libero', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--gpu-python', required=True, type=Path)
    parser.add_argument('--devices', default='0,1', help='CUDA ordinals for fitting')
    parser.add_argument('--cpu-jobs', type=int, default=5, help='concurrent simulation jobs, each may fork workers')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    ids = [int(x) for x in args.devices.split(',')]
    if len(set(ids)) != len(ids) or min(ids)<0 or args.cpu_jobs<1:
        parser.error('Supply distinct nonnegative GPU ordinals and a positive CPU job count.')
    # Do not resolve a venv symlink to the base interpreter.
    fit = args.gpu_python.absolute()
    if not fit.is_file():
        parser.error('--gpu-python must point to a fitting environment interpreter')
    work = args.work.resolve()
    if (work/'rebuilt').exists():
        parser.error('Export already exists. Use a new workspace for a new build.')
    setup(work, args.libero.resolve())
    devices = queue.Queue()
    for i in ids:
        devices.put(i)
    if len(PLAN)!=60 or PLAN[59]['job']!='assembled_controller':
        raise RuntimeError('This schedule requires the included 60-job plan.')
    def one(i):
        job = PLAN[i]
        gpu = devices.get() if job['gpu'] else -1
        try:
            cfg=SimpleNamespace(work=work, resume=args.resume, gpu=gpu, gpu_python=str(fit))
            print(datetime.now(timezone.utc).isoformat(), 'start', i, job['job'], gpu, flush=True)
            run_job(job, cfg)
            print(datetime.now(timezone.utc).isoformat(), 'done', i, job['job'], flush=True)
        finally:
            if gpu>=0:
                devices.put(gpu)

    with ThreadPoolExecutor(args.cpu_jobs) as cpu, ThreadPoolExecutor(len(ids)) as cuda:
        jobs={}
        def submit(numbers):
            for i in numbers:
                jobs[i]=(cuda if PLAN[i]['gpu'] else cpu).submit(one,i)
        def wait(numbers):
            for i in numbers:
                jobs[i].result()
        def stage(numbers):
            submit(numbers)
            wait(numbers)
        # Each first-stage CNN can start as soon as its own frame shards exist.
        submit([0,1,*range(2,9),*range(16,23)])
        frames={jobs[i]:i for i in range(2,9)}
        for done in as_completed(frames):
            done.result()
            submit([frames[done]+7])
        wait(range(23))
        # The seven second-stage CNNs overlap the CPU search and labelling jobs.
        submit(range(23,30))
        for i in range(30,38):
            stage([i])
        stage(range(38,43))
        stage(range(43,46))
        stage([46])
        stage([47])
        stage([48,49])
        stage([50])
        wait(range(23,30))
        stage([51])
        stage([52])
        for i in range(53,56):
            stage([i])
            submit([i+3])
        wait(range(56,59))
        stage([59])
    export(work)


if __name__ == '__main__':
    main()
