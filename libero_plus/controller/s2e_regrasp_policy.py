"""Recover a missed grasp during a sequence of transfers.

A failed lift can trigger another wrist observation. The policy updates
only the failed target and retains the other role bindings. The recovery
networks use the measured tracking history and the revised target to
select another approach. An empty second grasp can stop execution."""

from s2e_edge_contact_policy import Policy as Base
from s2e_motion_selection import Motion,view,CAP,mlp,np
from s2e_inclined_grasps import inputs,retry
class NoHold(Exception):pass
class Policy(Base):
    def run(self):
        try:yield from super().run()
        except NoHold:self.stop='empty_after_recovery'
    def take(self,kind,a,b,base,plane,gripcode,style,*args,**kw):
        name=next((n for n in self.want if self.xy[n] is a),None)
        if (not self.role and len(self.want)==2) or name is None or kw.get('approach') is not None or args:
            yield from super().take(kind,a,b,base,plane,gripcode,style,*args,**kw)
            return
        self.can_retry=True;self.again=False
        for u in Motion.take(self,kind,a,b,base,plane,gripcode,style,**kw):
            if self.again:break
            yield u
        self.can_retry=False
        if not self.again:return
        self.again=False
        past=self.evs[self.j0:]
        rec=dict(role=int(self.role),item=name,kind=kind,t=int(self.index),prior=a.tolist())
        self.extra.setdefault('recovery',[]).append(rec)
        yield from self.go('rescan',view(self.s,self.i,self.reg),limit=28)
        fresh,c,px=self.eye.predict(self.v,self.im(),self.want)
        self.db.append(dict(t=self.index,px=px.tolist(),conf=[float(c[n])for n in self.want],world=[fresh[n].tolist()for n in self.want]))
        # Replace only the failed object's location. Preserve identity bindings for later skills.
        pt=fresh[name];p=a.copy()
        use=bool(np.isfinite(pt).all() and c[name]>.19 and np.linalg.norm(pt[:2]-a[:2])<.165)
        if use:p[:2]=pt[:2]
        left=CAP[self.s]-self.index
        x=inputs(kind,p,b,base,gripcode,style,self.role,past,left)
        y=mlp(self.reg['rescue'],x)
        desc=next((e for e in reversed(past)if e[1]=='descend'),None)
        if kind=='pack' and desc is not None and desc[3][2]>.02:
            y=mlp(self.reg['angle'],x)
        k=int(np.argmax(y))
        rec.update(used=use,measured=pt.tolist(),conf=float(c[name]),chosen=k,confidence=float(y[k]),remaining=left,obs=p.tolist(),scores=y.tolist(),x=x.tolist())
        for u in retry(self,kind,p,b,base,plane,gripcode,style,kw,k):
            if self.stage=='carry':
                rec.update(retry_gap=self.gap)
                if self.gap is not None and self.gap<.004 and self.extra['decisions'][-1]['prob']<.27:
                    rec['stopped']=True
                    raise NoHold()
            yield u
