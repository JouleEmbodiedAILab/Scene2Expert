from pathlib import Path
import json, os
out=Path('out')
reg=json.load(open(out/'motion_priors.json'))['reg']
reg['eyes']=['wrist_'+str(i)for i in range(7)]
(out/(os.environ['SCENE2EXPERT_JOB']+'.json')).write_text(json.dumps(dict(reg=reg)))
