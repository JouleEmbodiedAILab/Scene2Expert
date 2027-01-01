"""Record the original candidate index before dispatch to a motion set."""

from s2e_combined_motions import Policy as System
from s2e_motion_selection import *
class Policy(System):
    def select(self):
        top=super().select()
        self.extra['original_code']=top
        return top
    def take(self,kind,a,b,base,plane,gripcode,style,*args,**kwargs):
        if self.mode not in ['both','renew'] or self.role or len(self.want)!=2 or kind=='book':
            yield from super().take(kind,a,b,base,plane,gripcode,style,*args,**kwargs);return
        self.can_retry=True
        if self.mode=='renew':self.mode='both'
        for u in Motion.take(self,kind,a,b,base,plane,gripcode,style,*args,**kwargs):
            if self.again:break
            yield u
        if not self.again:return
        self.again=False;self.can_retry=False
        t=10*self.s+self.i
        fg=gfeatures(t,self.evs[self.j0:],0)[41:]
        yield from super().go('reobserve',view(self.s,self.i,self.reg),limit=29)
        self.conf.clear();self.look()
        x=np.r_[features(t,self.xy),fg]
        v=mlp(self.reg['recover'],x);k=int(np.argmax(v))
        self.extra['decisions'][-1].update(recovery_code=k,recovery_value=float(v.max()))
        j,h=choose_params(kind,k,gripcode)
        yield from Motion.take(self,kind,self.xy[self.want[0]],self.xy[self.want[-1]],base,plane,j,h,*args,**kwargs)
