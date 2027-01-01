"""Observation and target types for operational space control."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
@dataclass(frozen=True)
class Sensor:
    p:np.ndarray
    q:np.ndarray
    g:np.ndarray
    front:np.ndarray|None
    wrist:np.ndarray|None
    @classmethod
    def read(cls,o):
        return cls(*(np.array(o[k],float) for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')),
                   *(np.ascontiguousarray(o[k]) if k in o else None for k in ('agentview_image','robot0_eye_in_hand_image')))
    @property
    def r(self):
        return Rotation.from_quat(self.q)
    def vec(self):
        return np.r_[self.p,self.q,self.g]
@dataclass
class Aim:
    stage:str
    p:np.ndarray|None=None
    r:Rotation|None=None
    grip:float=-1.
    gain:float=.90
    speed:float=1.
    ang:float=.6
    def vector(self):
        return np.r_[np.full(3,np.nan) if self.p is None else self.p,
                     np.full(4,np.nan) if self.r is None else self.r.as_quat(),self.grip,self.gain,self.speed,self.ang]
    def action(self,s):
        dp=np.zeros(3) if self.p is None else np.array(self.p,float)-s.p
        dr=np.zeros(3) if self.r is None else (self.r*s.r.inv()).as_rotvec()
        return np.r_[np.clip(dp*self.gain/.05,-self.speed,self.speed),np.clip(dr*self.gain/.5,-self.ang,self.ang),np.clip(self.grip,-1,1)]
