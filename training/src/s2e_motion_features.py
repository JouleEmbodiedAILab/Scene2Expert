"""Construct the inputs for motion ranking and stage transitions.

The ranker uses a family inferred from language, up to four horizontal
locations, relative displacements and radii. Handoff features combine the
family and role with tracking errors and gripper measurements. The order
of the event names and the scale factors are shared by training and control.
The final sigmoid produces one score per output channel."""

import numpy as np
def features(t,P):
    v=np.zeros((4,3));v[:len(P)]=list(P.values())
    xy=v[:,:2]
    pair=np.r_[xy[1]-xy[0],xy[len(P)-1]-xy[0]]
    return np.r_[np.eye(40)[t]*2.5,xy.ravel()*4,pair*3,np.sqrt((xy**2).sum(1))*3]
def gfeatures(t,ev,role):
    # Only proprioceptive tracking residuals and finger history.
    feats=[]
    for n in ['descend','grip','lift','carry','lower']:
        q=next((z for z in reversed(ev) if z[1]==n),None)
        if q is None:feats.extend([0.]*8)
        else:
            d=np.array(q[3])
            feats.extend([float(q[2]),*np.clip(d*70,-3,3),min(4,np.linalg.norm(d[:2])*80),min(4,abs(d[2])*80),q[4]*24,min(4,q[4]*500)])
    return np.r_[np.eye(40)[t],role,feats]
def mlp(weights,x):
    for i,(w,b) in enumerate(weights):
        x=np.asarray(w)@x+b
        if i!=len(weights)-1:x=x/(1+np.exp(-x.clip(-40,40)))
    return 1/(1+np.exp(-x.clip(-40,40)))
