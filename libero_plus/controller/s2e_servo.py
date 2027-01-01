"""Generate normalized actions from world-frame pose errors.

Lengths are in metres and angles in radians. The orientation error is
represented by a rotation vector. Each iteration uses fresh proprioception.
A stage can end on arrival, a fixed hold duration or a step limit. Events
record the terminal tracking error and finger gap for later decisions.
The gripper component is positive for closing and negative for opening."""

from s2e_visual_groups import *
from scipy.spatial.transform import Rotation as R
DOWN=R.from_quat([1.,0,0,0])
def ori(yaw=0,tilt=0,roll=0):
    return R.from_euler('ZYX',[yaw,tilt,roll])*DOWN
def z(p,h):return np.r_[p[:2],h]
def axis(angle,r):return np.array([-np.sin(angle),np.cos(angle)])*r
def wrap(y):return (y+np.pi/2)%np.pi-np.pi/2
def grasp(kind,j,h):
    # Each row is a reusable physically defined candidate. All selectors use data from source scenes.
    k=j%8;b=j//8
    if kind in ('rim','mug','white'):
        radius={'rim':.034,'mug':.036,'white':.032}[kind]
        angle=k*np.pi/4
        delta=axis(angle,radius)
        dz=([.001,.013,-.006,.009] if kind=='rim' else [.008,.018,-.001,.012])[b%4]
        return delta,h+dz,wrap(angle)
    if kind=='pot':
        handles=[(0,.070,0),(.001,.068,-.014),(0,.060,.002),(0,.067,.011),(0,0,.026),(0,0,.043),(0,0,.063),(0,.051,.012)]
        x,y,dz=handles[k]
        return np.array([x,-y]),h+dz,([np.pi/2,-np.pi/2,0,.23][b%4] if k not in (4,5,6) else [0,np.pi/2,.7,-.7][b%4])
    if kind=='book':
        return np.array([0.,0.]),h+[.012,-.005,.027,-.02][k%4],[-.785,.785,-.63,.65][(j//4)%4]
    if kind=='wine':return np.zeros(2),h+[.01,.027,-.012,-.035,.042,.003,.019,-.02][k],b%2*1.40
    return np.zeros(2),h+[0.,.009,.021,-.007,.031,.014,-.013,.005][k],[0.,-1.57,1.57,.19][b%4]
def parameter(kind,j,pt,base,style):
    delta,gh,yaw=grasp(kind,j,base);tilt=[0.,.22,.40,.10,.32,.0,.50,.17][style%8]
    head=R.from_euler('y',-tilt)*ori(yaw)
    return delta,gh,head
class Motion:
    def __init__(self):
        self.evs=[];self.db=[];self.index=0;self.gap=None;self.stop=None
        self.branch=0;self.stage='start';self.serial=0;self.limit=False;self.cmd=np.zeros(7)
        self.extra={}
    def step(self,v,im=None):
        self.v=np.asarray(v,dtype=float);self.im=im
        if self.stop:return None
        try:
            self.cmd=next(self.plan);self.index+=1;return self.cmd
        except StopIteration:
            self.stop=self.stop or 'plan_end'
            return None
    def go(self,stage,goal,rot=DOWN,grip=-1,cap=.99,eps=.007,limit=32,hold=0,turn=.087):
        self.serial+=1;self.stage=stage
        p=np.array(goal,float);self.aim=np.r_[p,rot.as_quat(),grip]
        self.limit=False
        for k in range(hold or limit):
            v=self.v;err=p-v[:3];dr=(rot*R.from_quat(v[3:7]).inv()).as_rotvec()
            if not hold and k>=2 and err@err<eps**2 and dr@dr<turn**2:break
            self.substep=k
            yield np.r_[np.clip(err*31,-cap,cap),np.clip(dr*3.5,-.9,.9),grip]
        else:self.limit=not hold
        if stage=='lift':self.gap=float(np.ptp(self.v[7:]))
        self.evs.append([self.index,stage,self.limit,(self.v[:3]-p).round(5).tolist(),round(float(np.ptp(self.v[7:])),5)])
    def take(self,kind,a,b,base,plane,gripcode,style,outshift=(0,0),safe=None,exit_yaw=None,drop=None,approach=None):
        d,h,q=parameter(kind,gripcode,a,base,style)
        x=a[:2]+d;y=b[:2]+d+np.array(outshift)
        qout=q
        if exit_yaw is not None:
            rot=R.from_euler('z',exit_yaw)
            qout=rot*q;y=b[:2]+rot.apply(np.r_[d,0])[:2]+np.array(outshift)
        bias=style%8
        lo=h+plane-a[2] if drop is None else drop
        high=max(h+.126,lo+.088) if safe is None else safe
        up=z(x,min(high,h+.165))
        yield from self.go('over',up,q,eps=.013,limit=38)
        yield from self.go('approach',z(x,h+.041),q,cap=.69,eps=.004,limit=23)
        yield from self.go('descend',z(x,h),q,cap=.35,eps=.0023,limit=16)
        yield from self.go('grip',z(x,h),q,1,hold=10)
        yield from self.go('lift',z(x,high),q,1,cap=.74,eps=.013,limit=33)
        if bias in (3,4,5,6):
            mid=(x+y)*.5+[-.065 if bias!=5 else -.11,0.]
            yield from self.go('bend',z(mid,high),q,1,eps=.025,limit=26)
        if approach is not None:
            yield from self.go('waypoint',z(y+approach[:2],high),qout,1,eps=.012,limit=46)
            yield from self.go('insert',z(y+approach[:2],lo+approach[2]),qout,1,eps=.009,limit=32)
        else:yield from self.go('carry',z(y,high),qout,1,cap=.96,eps=.008,limit=54)
        yield from self.go('lower',z(y,lo),qout,1,cap=.64,eps=.005,limit=34)
        yield from self.go('release',z(y,lo),qout,-1,hold=10)
        if approach is not None:yield from self.go('retract',z(y+approach[:2],lo+approach[2]),qout,eps=.014,limit=30)
        yield from self.go('withdraw',z(y if approach is None else y+approach[:2],high),qout,eps=.019,limit=29)
