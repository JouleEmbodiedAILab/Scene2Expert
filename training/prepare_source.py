"""Copy the original LIBERO workcells and simulator code into an empty source tree."""
from pathlib import Path
import argparse
import shutil

SUITES=('libero_spatial','libero_object','libero_goal','libero_10')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout',type=Path,help='Original LIBERO repository')
    parser.add_argument('output',type=Path,help='New, separate directory')
    args=parser.parse_args()
    source=args.checkout.resolve()/'libero/libero'
    output=args.output.resolve()
    files=[source/'__init__.py']
    for name in ('assets','envs','benchmark','utils'):
        part=source/name
        if not part.is_dir():
            parser.error('Missing original LIBERO directory '+str(part))
        files.extend(x for x in part.rglob('*') if x.is_file() and '__pycache__' not in x.parts and x.suffix!='.pyc')
    for suite in SUITES:
        tasks=sorted((source/'bddl_files'/suite).glob('*.bddl'))
        if len(tasks)!=10:
            parser.error('Expected ten task definitions in '+suite)
        files.extend(tasks)
    if source in output.parents or output==source:
        parser.error('Choose a destination outside the source tree.')
    output.mkdir(parents=True,exist_ok=False)
    for f in files:
        target=output/'libero/libero'/f.relative_to(source)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target)
    print('Prepared 40 original tasks in',output)


if __name__=='__main__':
    main()
