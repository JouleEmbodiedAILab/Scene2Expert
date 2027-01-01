"""Generate drawer and plate motions that approach the contact surface
from an edge. Family 21 uses the measured endpoint of the pull to place
the bowl. Family 22 uses the stove reference to set the push direction
and a second approach to maintain contact with the plate."""

from s2e_transfer_geometry import *
class Edge:
    def perform(self,P,k):
        self.code=k;self.role=0;t=10*self.s+self.i
        a,b=[P[n]for n in self.want]
        if t==22:
            # Maintain near-rim pressure on a push, then approach again behind the disk.
            goal=b+[.21,0,0];d=goal[:2]-a[:2];d=d/np.linalg.norm(d)
            yaw=np.arctan2(-d[0],d[1])
            q=ori(yaw,0,[-.11,-.26,-.42,-.06][k%4])
            dist=[.019,.007,.026,.015][k//4%4]
            h=a[2]+[.005,.009][k//16]
            p=z(a[:2]+d*dist,h)
            yield from self.go('behind',p+[0,0,.107],q,1)
            yield from self.go('touch',p,q,1,cap=.54,eps=.003)
            aim=z(goal[:2]+d*(dist+.023),h)
            yield from self.go('push',aim,q,1,cap=.65,limit=46)
            now=self.v[:3].copy()
            q=ori(yaw,0,-.65 if k%2 else -.35)
            rear=z(now[:2]-d*[.121,.154][k//8%2],h+.001)
            yield from self.go('unload',rear+[0,0,.079],q,1,limit=20)
            yield from self.go('reengage',rear,q,1,cap=.56,limit=22)
            yield from self.go('push_again',z(goal[:2]-d*.054,h+.004),q,1,cap=.46,limit=47)
        elif t==21:
            angle=[-1.13,-1.24,-1.35,-1.48][k%4]
            q=ori(0,0,angle)
            p=a+[[.015,.033][k//16],0,[0,.005][k//4%2]]
            yield from self.go('face_drawer',p+[0,.1,.08],q,limit=31)
            yield from self.go('level',p+[0,.089,0],q,limit=19)
            yield from self.go('approach_handle',p,q,cap=.55,eps=.003,limit=21)
            yield from self.go('grip_handle',p,q,1,hold=8)
            yield from self.go('pull',p+[0,.129,0],q,1,cap=.43,limit=28)
            y=self.v[1]
            yield from self.go('ungrip',self.v[:3].copy(),q,hold=6)
            yield from self.go('clear',self.v[:3]+[0,.06,.086],q,limit=12)
            self.role=1
            j=[15,14,6,7][k//4%4]
            yield from self.go('side',z(b+[0,.097,0],1.167),DOWN,limit=19)
            yield from self.take('rim',b,np.array([a[0],y,a[2]]),b[2],0,j,0,drop=a[2]+.055,safe=a[2]+.144,outshift=[0,-.067])
class Try(Edge,Skills):pass
