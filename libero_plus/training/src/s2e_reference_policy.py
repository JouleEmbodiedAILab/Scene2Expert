"""Inference only. One semantic key, wrist RGB at survey and current proprioception."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from s2e_keypoint_network import Eye,decode
DOWN=Rot.from_quat([1.,0.,0.,0.])
class Detector:
    def __init__(self,filename):
        ck=torch.load(filename,map_location='cpu',weights_only=True)
        self.m=Eye().eval()
        self.m.load_state_dict(ck['weights'])
        self.z=np.asarray(ck['z'])
        self.names=ck['names']
    @torch.inference_mode()
    def locate(self,v,image,j):
        idx=[j,10]
        heat=self.m(torch.from_numpy(image.copy()).permute(2,0,1)[None].float()/127.5-1)
        uv,confidence=decode(heat[:,idx])
        uv=uv[0].numpy()
        # Pinhole inverse projection using the wrist rig measured in original simulation.
        T=Rot.from_quat(v[3:7]).as_matrix()
        origin=v[:3]+T@np.array([.05,0,-.097])
        M=T@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
        ray=np.c_[(uv-63.5)*(np.tan(np.deg2rad(37.5))/64),-np.ones(2)]@M.T
        pos=origin[:2]+ray[:,:2]*((self.z[idx]-origin[2])/ray[:,2])[:,None]
        return pos,confidence[0].numpy(),uv

def object_skills(p):
    a,b=p.xy;h=p.h
    yield from p.move('over',a,.285)
    yield from p.move('approach',a,h+.061,cap=.54,eps=.004)
    yield from p.move('descend',a,h,cap=.31,limit=22,eps=.0018)
    yield from p.move('grip',a,h,1,limit=12,eps=0)
    yield from p.move('lift',a,.296,1,cap=.54,limit=40)
    yield from p.move('transfer',b,.296,1,cap=.72,limit=66)
    yield from p.move('lower',b,.17+h,1,cap=.40,limit=20)
    yield from p.move('release',b,.17+h,-1,limit=12,eps=0)
    yield from p.move('withdraw',b,.32,limit=18)
class ObjectControl:
    def __init__(self,detector,semantic,heights):
        self.det=detector;self.key=semantic
        self.j=detector.names.index(semantic);self.h=heights[semantic]
        self.t=0;self.stop=None;self.plan=self.run()
        self.xy=None;self.db=[];self.gap=None
    def step(self,proprio,image=None):
        if self.stop:return None
        self.v=np.asarray(proprio,float);self.im=image
        try:
            out=next(self.plan);self.t+=1
            return out
        except StopIteration:
            if not self.stop:self.stop='plan_end'
            return None
    def move(self,stage,xy,z,g=-1,cap=.80,limit=40,eps=.006,yaw=0.):
        self.stage=stage;target=np.r_[xy,z];orientation=Rot.from_euler('z',yaw)*DOWN
        self.aim=np.r_[target,orientation.as_quat(),g]
        for i in range(limit):
            delta=target-self.v[:3]
            dr=(orientation*Rot.from_quat(self.v[3:7]).inv()).as_rotvec()
            if i>=3 and np.linalg.norm(delta)<eps and np.linalg.norm(dr)<.08945:break
            yield np.r_[np.clip(delta*26,-cap,cap),np.clip(dr*3,-.55,.55),g]
        if stage=='lift':self.gap=float(np.ptp(self.v[7:9]))
    def locate(self):
        rgb=self.im() if callable(self.im) else self.im
        if rgb is None:raise ValueError('missing wrist RGB')
        p,c,uv=self.det.locate(self.v,rgb,self.j)
        self.db.append(dict(t=self.t,xy=p.tolist(),confidence=c.tolist(),pixels=uv.tolist()))
        return p,c,uv
    def run(self):
        yield from self.move('survey',[-.105,-.016],.493,limit=32)
        self.xy,_,_=self.locate()
        if not np.isfinite(self.xy).all() or np.abs(self.xy).max()>.56:
            self.stop='invalid';return
        yield from object_skills(self)
