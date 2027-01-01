"""Project wrist keypoints onto calibrated horizontal planes.

The input vector contains the measured world position, an XYZW quaternion
and two finger positions. The checkpoint supplies the height of each
channel in metres. The controller estimates horizontal position from the
current image, then keeps the more confident estimate across survey views.
The image callback records which observations the policy requested."""

from s2e_task_roles import *
from s2e_keypoint_network import Eye,decode
import torch
import json
from pathlib import Path
from functools import lru_cache
torch.set_num_threads(1)
class Vision:
    def __init__(self,weights):
        ck=torch.load(weights,map_location='cpu',weights_only=True)
        self.model=Eye().eval();self.model.load_state_dict(ck['weights'])
        self.names=ck['names'];self.z=np.array(ck['z'])
    @torch.inference_mode()
    def predict(self,v,im,keys):
        h=self.model(torch.from_numpy(im.copy()).permute(2,0,1)[None].float()/127.5-1.)
        indices=[self.names.index(k) for k in keys]
        u,c=decode(h[:,indices]);uv=u[0].numpy();c=c[0].numpy()
        M=R.from_quat(v[3:7]).as_matrix()
        cam=v[:3]+M@[.05,0,-.097]
        rays=np.c_[(uv-63.5)*np.tan(np.deg2rad(37.5))/64.,-np.ones(len(keys))]@(M@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])).T
        P=cam+rays*((self.z[indices]-cam[2])/rays[:,2])[:,None]
        score=c*np.clip((np.minimum(uv,127-uv).min(1)-2)/10,.01,1)
        return dict(zip(keys,P)),dict(zip(keys,score)),uv
@lru_cache(None)
def loadcam(root,name):
    return Vision(Path(root)/(name+'.pt'))
class Closed(Skills):
    def __init__(self,s,i,reg,root,mode='best'):
        super().__init__(s,i,reg)
        self.root=root;self.mode=mode;self.role=-1;self.code=-1;self.plan=self.run()
        self.eye=loadcam(root,reg['eyes'][self.g])
        self.xy={};self.conf={}
    def look(self):
        image=self.im()
        a,c,p=self.eye.predict(self.v,image,self.want)
        self.db.append(dict(t=self.index,px=p.tolist(),conf=[float(c[n]) for n in self.want],world=[a[n].tolist()for n in self.want]))
        for n in self.want:
            if n not in self.conf or self.conf[n]<c[n]:
                self.xy[n]=a[n];self.conf[n]=float(c[n])
    def observe(self):
        survey=view(self.s,self.i,self.reg)
        yield from self.go('survey',survey,limit=35)
        self.look()
        if self.mode!='single' and min(self.conf.values())<.36:
            name=min(self.conf,key=self.conf.get);p=self.xy[name]
            views=VIEWS[self.g];v=min(views,key=lambda v:np.linalg.norm(p[:2]-np.array(v[:2])-[.05,0])+(1 if np.allclose(v,survey)else 0))
            yield from self.go('observe',v,limit=25)
            self.look()
    def select(self):
        return int(self.reg.get('best',{}).get(str(10*self.s+self.i),0))
    def run(self):
        yield from self.observe()
        if any((not np.isfinite(p).all()) or (np.abs(p[:2]).max()>.6)for p in self.xy.values()):
            self.stop='vision_outside';return
        k=self.select()
        yield from self.perform(self.xy,k)
