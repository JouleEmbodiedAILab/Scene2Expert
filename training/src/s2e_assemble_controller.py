"""Merge parameters selected on source tasks before deployment."""
from pathlib import Path
import json,sys,os
path=Path('out')
reg={}
for n in sys.argv[1:]:reg.update(json.load(open(path/(n+'.json')))['reg'])
(path/(os.environ['SCENE2EXPERT_JOB']+'.json')).write_text(json.dumps(dict(reg=reg,selected=sys.argv[1:])))
