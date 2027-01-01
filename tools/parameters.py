"""Count unique trainable coefficients. No simulator or Internet required."""
from pathlib import Path
import json
import sys

root=Path(__file__).resolve().parents[1]/'controller'
sys.path.insert(0,str(root))
import torch
from s2e_keypoint_network import Eye

m=json.loads((root/'model.json').read_text())
def eye_count(name):
    net=Eye()
    net.load_state_dict(torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)['weights'])
    return sum(p.numel() for p in net.parameters())
visual={n:eye_count(n) for n in m['eyes']}
heads={name:sum(len(w)*len(w[0])+len(b) for w,b in m[name])
       for name in ('rank','hold','release','rescue','angle','seat')}
shared=max(visual.values())+sum(heads[n]for n in ('rank','hold','release'))
print(json.dumps(dict(cnn=visual,mlp=heads,neural_total=sum(visual.values())+sum(heads.values()),
      bound_with_retries=shared+heads['rescue']+heads['angle'],
      bound_with_insert=shared+heads['seat'],
      deployment_bytes=sum(p.stat().st_size for p in root.iterdir()
           if p.suffix in ('.py','.pt','.json'))),indent=2))
