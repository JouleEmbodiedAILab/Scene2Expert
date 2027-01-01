"""One shared rim transfer. Class-specific pose parameters are supplied by source searches."""
import numpy as np
from s2e_reference_policy import ObjectControl

class SpatialControl(ObjectControl):
    def __init__(self,detector,semantic,config):
        self.det=detector;self.key=semantic
        self.j=detector.names.index(semantic) if detector is not None else None
        self.cfg=config;self.t=0;self.stop=None;self.plan=self.run()
        self.xy=None;self.db=[];self.gap=None
    def run(self):
        pos=np.asarray(self.cfg['view'])
        yield from self.move('survey',pos[:2],pos[2],limit=35)
        self.xy,_,_=self.locate()
        if not np.isfinite(self.xy).all() or np.abs(self.xy).max()>.58:
            self.stop='invalid';return
        yield from self.transfer(self.det.z[self.j],self.det.z[10])
    def transfer(self,src,dst):
        yaw=self.cfg['yaw'];delta=np.asarray(self.cfg['delta'])
        a,b=self.xy+delta
        h=src+self.cfg['dz']
        high=min(max(src+.142,dst+.24),1.357)
        low=dst+self.cfg['dz']+.052
        yield from self.move('over',a,high,yaw=yaw,limit=32)
        yield from self.move('approach',a,h+.050,cap=.55,eps=.004,yaw=yaw,limit=21)
        yield from self.move('descend',a,h,cap=.27,eps=.002,limit=18,yaw=yaw)
        yield from self.move('grip',a,h,1,limit=10,eps=0,yaw=yaw)
        yield from self.move('lift',a,high,1,cap=.50,limit=27,yaw=yaw)
        yield from self.move('transfer',b,high,1,cap=.72,limit=42,yaw=yaw)
        yield from self.move('lower',b,low,1,cap=.49,limit=32,yaw=yaw)
        yield from self.move('release',b,low,-1,limit=10,eps=0,yaw=yaw)
        yield from self.move('withdraw',b,high,limit=16,yaw=yaw)
