"""Estimate how to make contact after inserting and releasing an object.

The state includes six stage summaries, the current position relative to
the intended contact, the approach quaternion and the requested travel.
A missing stage leaves the ordinary press in place. Candidate adjustments
change the transverse offset, contact height and wrist tilt."""

from s2e_servo import *
def state(owner,p,travel,q):
    ev=owner.evs
    if not ev or ev[-1][1]!='retract' or not any(a[1]=='insert'for a in ev):return
    a=[]
    for n in ('descend','lift','insert','lower','release','retract'):
        r=next((r for r in reversed(ev) if r[1]==n),None)
        if r is None:return
        a.extend([int(r[2]),*np.clip(np.array(r[3])*40,-4,4),r[4]*25])
    return np.r_[a,owner.v[:3]-p,q.as_quat(),travel]
def adjust(p,travel,q,k):
    # Transverse and height adjustments of the contact face, in metres.
    x=[0.,.029,.057,-.030,.085][k%5]
    h=[0.,.026,.048,-.017,.012][k//5]
    tilt=[0.,0.,.16,0.,-.30][k//5]
    return p+np.array([x,0.,h]),travel,R.from_rotvec([tilt,0.,0.])*q
