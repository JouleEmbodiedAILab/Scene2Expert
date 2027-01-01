"""Summarize Scene2Expert results by LIBERO-Plus suite and perturbation."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REG=json.loads((ROOT/'controller'/'registry.json').read_text())
N=sum(v['count'] for v in REG.values())
FIELDS='suite id category seed state_index warm limit steps total_steps status stop route skill success renderer gpu seconds constructor_retries wrist_reads recovery_calls insertion_corrections'.split()


def read_records(p):
    if p.is_file():
        with p.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                row['id']=int(row['id'])
                row['success']=row['success'].lower() in ['1','true']
                yield row
    else:
        for s in REG:
            for f in sorted((p/s).glob('????.json')):
                yield json.loads(f.read_text(encoding='utf-8'))


def as_table(path,fields,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def summary(source,dest):
    data={}
    for row in read_records(source):
        k=(row['suite'],row['id'])
        if k in data or not 1<=k[1]<=REG[k[0]]['count']:
            raise ValueError(f'Duplicate or unknown variant {k}')
        if 'vision' in row:
            row.update(wrist_reads=len(row['vision']),recovery_calls=len(row['detail'].get('recovery',[])),insertion_corrections=len(row['detail'].get('seating',[])))
        data[k]=row
    if not data:raise ValueError('No native results were found')
    dest.mkdir(exist_ok=True,parents=True)
    values=list(data.values())
    failures=[r for r in values if r['status']=='error']
    complete=len(data)==N and not failures
    rows=[]
    def group(kind,label,subset):
        won=sum(bool(r['success'])for r in subset)
        n=len(subset)
        rows.append(dict(group=kind,name=label,success=won,n=n,percent=round(won*100/n,6) if n else '',
                         errors=sum(r['status']=='error' for r in subset)))
    for s in REG:group('suite',s,[r for r in values if r['suite']==s])
    for c in sorted({r.get('category','')for r in values}):
        group('perturbation',c,[r for r in values if r.get('category','')==c])
    group('all','Total' if complete else 'Recorded only',values)
    # Keep the episode table portable. Do not include assets or benchmark instructions.
    as_table(dest/'episodes.csv',FIELDS,[dict(r,success=int(r['success']))for r in values])
    as_table(dest/'scores.csv',list(rows[0]),rows)
    as_table(dest/'errors.csv',['suite','id','status','stop'],failures)
    out=['# Scene2Expert on LIBERO-Plus','',
         f'{len(data):,} of {N:,} variant records. {len(failures)} execution errors.','',
         '| Group | Name | Successful | Episodes | Rate | Errors |','|---|---|---:|---:|---:|---:|']
    for r in rows:
        rate=f"{r['percent']:.2f}%" if r['n'] else '—'
        out.append(f"| {r['group']} | {r['name']} | {r['success']} | {r['n']} | {rate} | {r['errors']} |")
    out+=['','Pooled success is the number of successful episodes divided by the number of recorded episodes. '
           'Each registered variant contributes one episode. Unrouted instructions count as unsuccessful. '
           'A partial run or a run with exceptions is marked as incomplete.']
    parts=[r for r in rows if r['group']=='perturbation']
    if complete and len(parts)==7:
        macro=sum(r['success']/r['n'] for r in parts)/7
        out.extend(['', f'The unweighted mean of the seven unrounded success rates is **{100*macro:.2f}%**.'])
    report='\n'.join(out)+'\n'
    (dest/'SCORES.md').write_text(report,encoding='utf8')
    print(report)
    return complete


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='run directory or episodes.csv')
    p.add_argument('--out',type=Path,default=Path('report'))
    a=p.parse_args()
    summary(a.source,a.out)
