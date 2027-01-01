"""Represent tilted approaches for recovery after a failed lift.

The recovery score uses measured motion and finger history. Candidate
indices specify physical offsets and rotations in the world frame. The
scorer need not infer the object name to apply an approach correction."""

from s2e_servo import *
from s2e_motion_features import gfeatures
kinds=['pack','pot','mug','white','rim','wine','book']
def inputs(kind,a,b,height,j,style,role,ev,rem):
    # Physical quantities and contact history only. No index of the task.
    a,b=np.array(a),np.array(b)
    return np.r_[np.eye(len(kinds))[kinds.index(kind)],a[:2]*6,b[:2]*4,(b-a)*3,a[2],(height-a[2])*30,
        np.sin(j*np.pi/4),np.cos(j*np.pi/4),style/5.,role,rem/350.,
        gfeatures(0,ev,role)[41:65]]
def retry(self,kind,a,b,base,plane,j,style,options,k):
    # Limit the first attempt to reserve time for transport.
    radius,h,rot=parameter(kind,j,a,base,style)
    known=kind in ('pack','wine')
    if known:
        ang=np.arctan2(a[1],a[0]+.52)
        tilt=[0.,.25,.45,.65,.78,.54,.39,.30][k%8]
        dx=[0.,0.,0.,0.,.002,-.006,.007,0.][k%8]
        dz=[0.,.008,.019,.001][k//8%4]
        if k%8==7:dz=-.005
        dr=ang if k%8 in (2,4,6) else 0.
        pitch=R.from_rotvec(np.array([np.sin(dr),-np.cos(dr),0])*tilt)
        yaw=(1.57 if k>=24 else 0)
        rot=pitch*ori(yaw)
        h=base+dz;radius=np.array([dx,0])
        if k>=32:
            # General inclinations about both horizontal axes. Independent of object name.
            t=k-32
            ang=(t%8)*np.pi/4
            tilt=[.21,.43,.64,.31][t//8]
            rot=R.from_rotvec(np.array([np.cos(ang),np.sin(ang),0])*tilt)*ori(0 if t<24 else np.pi/2)
            radius=np.array([np.sin(ang),-np.cos(ang)])*.0025
            h=base+(.005 if t<16 else .010)
    else:
        j2=j if k==0 else (k-1)%16
        radius,h,rot=parameter(kind,j2,a,base,[0,1,2,0][k//8%4])
    out=rot
    xy=a[:2]+radius;delta=radius
    if options.get('exit_yaw') is not None:
        q=R.from_euler('z',options['exit_yaw']);out=q*rot;delta=q.apply(np.r_[radius,0])[:2]
    target=b[:2]+delta+np.array(options.get('outshift',(0.,0.)))
    lo=options.get('drop',base+plane-a[2])
    high=options.get('safe',max(h+.137,lo+.085))
    high=max(high,lo+.048)
    yield from self.go('over',z(xy,min(high,h+.149)),rot,eps=.012,limit=33)
    yield from self.go('approach',z(xy,h+.043),rot,cap=.85,eps=.005,limit=20)
    yield from self.go('descend',z(xy,h),rot,cap=.41,eps=.0026,limit=14)
    yield from self.go('grip',z(xy,h),rot,1,hold=10)
    yield from self.go('lift',z(xy,high),rot,1,cap=.7,eps=.014,limit=29)
    yield from self.go('carry',z(target,high),out,1,eps=.010,limit=43)
    yield from self.go('lower',z(target,lo),out,1,cap=.67,eps=.005,limit=26)
    yield from self.go('release',z(target,lo),out,hold=9)
    yield from self.go('withdraw',z(target,high),out,eps=.018,limit=20)
