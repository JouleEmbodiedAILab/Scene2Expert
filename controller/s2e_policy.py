"""Apply insertion feedback to the closed-loop manipulation policy.

This is the deployment entry point selected by model.json. The parent
policy handles vision, initial motion selection and regrasp attempts.
A press after an insertion can use the separate seating expert. Without
the necessary event history the inherited motion runs unchanged."""

from s2e_regrasp_policy import Policy as Base
from s2e_insertion_feedback import state,adjust
from s2e_motion_features import mlp,np
class Policy(Base):
    def press(self,p,travel,q):
        x=state(self,p,travel,q)
        if x is not None:
            pred=mlp(self.reg['seat'],x)
            y=.4*pred+.6*np.array(self.reg['seat_prior'])
            k=int(np.argmax(y))
            self.extra.setdefault('seating',[]).append(dict(t=self.index,k=k,scores=y.tolist(),x=x.tolist()))
            p,travel,q=adjust(p,travel,q,k)
        yield from super().press(p,travel,q)
