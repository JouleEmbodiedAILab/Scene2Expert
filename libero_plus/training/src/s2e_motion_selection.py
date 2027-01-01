"""Select a motion and monitor the grip and placement phases.

An unavailable candidate has a negative prior. The controller ranks the
remaining motions once per decision and keeps the chosen approach during
execution. The hold and release heads examine completed motion stages.
Recovery also depends on the finger gap, tracking error and remaining
action budget. The evaluator records the decisions separately from success."""

from s2e_wrist_projection import Closed
from s2e_transfer_geometry import *
from s2e_motion_features import *
class Policy(Space,Closed):
    def select(self):
        t=10*self.s+self.i;P=self.xy
        base=np.array(self.reg['prior'][str(t)])
        pred=mlp(self.reg['rank'],features(t,P))
        alpha={'fixed':0.,'net':1.}.get(self.mode,.38)
        score=(1-alpha)*base+alpha*pred
        score[base<0]=-10
        self.order=np.argsort(-score).tolist()
        self.extra.update(rank=self.order[:4],value=score[self.order[:4]].tolist(),decisions=[])
        self.again=False;self.j0=0
        return self.order[0]
    def go(self,stage,*args,**kw):
        if stage=='over':self.j0=len(self.evs)
        yield from super().go(stage,*args,**kw)
        if stage not in ['lift','lower']:return
        task=self.s*10+self.i
        q='hold' if stage=='lift' else 'release'
        f=gfeatures(task,self.evs[self.j0:],self.role)
        prob=float(mlp(self.reg[q],f)[0]);err=self.aim[:3]-self.v[:3]
        rec=dict(t=self.index,role=self.role,key=q,prob=prob,gap=self.gap,action='pass')
        self.extra['decisions'].append(rec)
        if self.mode not in ['repair','rescue','both']:return
        if stage=='lift' and prob<.27 and self.gap<.004 and self.can_retry and not self.again and CAP[self.s]-self.index>=105:
            rec['action']='retry';self.again=True
        if stage=='lower' and self.mode!='rescue' and prob<.55 and self.gap is not None and self.gap>.003 and np.linalg.norm(err[:2])>.027 and CAP[self.s]-self.index>=24:
            rec['action']='reposition'
            goal=self.aim[:3].copy();rot=R.from_quat(self.aim[3:7])
            z0=max(goal[2],self.v[2])+.067
            q=R.from_euler('y',-.30)*rot
            yield from super().go('unblock',z(self.v,z0),q,1,limit=12)
            yield from super().go('recover_xy',z(goal,z0),q,1,limit=17)
            yield from super().go('recover_z',goal,q,1,cap=.58,limit=14)
    def take(self,kind,a,b,base,plane,gripcode,style,*args,**kwargs):
        self.can_retry=self.role==0 and len(self.want)==2
        def attempt(j,h):
            loop=super(Policy,self).take(kind,a,b,base,plane,j,h,*args,**kwargs)
            for u in loop:
                if self.again:return
                yield u
        yield from attempt(gripcode,style)
        if self.again:
            self.again=False;self.can_retry=False
            rot=R.from_quat(self.v[3:7]);yield from super().go('reopen',self.v[:3].copy(),rot,-1,hold=4)
            j,h=choose_params(kind,self.order[1],gripcode)
            yield from attempt(j,h)
    def run(self):
        self.can_retry=False
        yield from super().run()
