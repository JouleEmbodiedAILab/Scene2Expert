"""Generate the third set of manipulation alternatives.

The candidate index controls the contact choice within this set. The
role sequence comes from the task program. The servo recomputes each
action from measured position and orientation as the sequence advances."""

from s2e_transfer_geometry import *
class Option(Space):
    def stow(self,a,b,k):
        j=[3,3,3,5][k%4]
        d,h,q=parameter('mug',j,a,a[2],0);u=a[:2]+d
        yield from self.go('over',z(u,h+.133),q)
        yield from self.go('descend',z(u,h),q,cap=.57,eps=.003)
        yield from self.go('grip',z(u,h),q,1,hold=11)
        yield from self.go('lift',z(u,h+.120),q,1,cap=.65)
        qout=R.from_euler('x',[1.43,1.25,1.55,1.35][k//4%4])*q
        pos=z(b[:2]+d+[[-.021,-.039,-.015,-.03][k%4],0],b[2]-(.102 if k<16 else .095))
        yield from self.go('insert',pos+[0,-.175,.022],qout,1)
        yield from self.go('lower',pos,qout,1,cap=.52,limit=30)
        end=self.v[:3].copy()
        yield from self.go('release',end,qout,hold=9)
        yield from self.go('retract',end+[0,-.13,.044],qout)
        yield from self.press(b+[-.034,-.18,-.128],.18,ori(0,0,1.23)*R.from_euler("z",1.57))
        yield from self.go('back',b+[0,-.248,-.104],ori(0,0,1.46),1)
        self.role=1
        yield from self.close_door(b,1)
        yield from self.press(b+[.045,-.174,-.084],.125,ori(0,0,1.28))

    def slide(self,a,b,k):
        d=b[:2]-a[:2];d=d/np.linalg.norm(d)
        # A contact can be made at the near edge, inside the rim or on the upper face.
        q=ori(np.arctan2(-d[0],d[1]),0,[-.18,-.36,-.46,-.09][k//4%4])
        dist=[.019,.030,.007,.022][k%4]
        u=z(a[:2]+d*dist,a[2]+[.005,.009][k//16])
        yield from self.go('behind',u+[0,0,.134],q,1)
        yield from self.go('touch',u,q,1,cap=.46,eps=.003)
        yield from self.go('push',z(b[:2]+d*(dist+.011),u[2]),q,1,cap=[.56,.39][k//16],limit=75)
    def perform(self,P,k):
        self.code=k;self.role=0;t=self.s*10+self.i
        X=[P[n]for n in self.want];a=X[0];b=X[-1]
        if t==31:
            j=[10,6,2,14][k%4]
            yield from self.take('rim',a,b,a[2],0,j,0,drop=b[2]+.065,safe=b[2]+.235,outshift=[0,.091])
            self.role=1
            p=b+[[.016,.037,.054,.074][k//4%4],0,[.008,.014][k//16]]
            q=ori([0,.18,.33,.1][k%4],0,[.95,1.19][k//16])
            yield from self.go('escape',p+[0,-.048,.168],DOWN,1)
            yield from self.go('face',p+[0,-.056,.084],q,1,limit=29)
            yield from self.go('level',p+[0,-.045,0],q,1,limit=23)
            yield from self.go('press',p+[0,.212,0],q,1,limit=58,cap=.62)
        elif t==22:yield from self.slide(a,b+[.21,0,0],k)
        elif t==21:
            end=yield from self.drawer(a,[8,4,9,0][k//8],True)
            self.role=1
            j=[15,10,14,6,0,8,7,10][k%8]
            if k%2:yield from self.go('escape',z(b+[0,.085,0],1.18),DOWN,limit=15)
            yield from self.take('rim',b,end,b[2],0,j,0,drop=a[2]+.055,safe=a[2]+.154,outshift=[0,[-.072,-.052][k%2]])
        elif t==33:
            for r,c in enumerate(X[:2]):
                self.role=r
                offset=np.array([[.045,0],[0,.043],[-.043,0],[0,-.043],[.032,.035],[-.031,-.035],[-.032,.033],[.035,-.035]][k//4])
                yield from self.take('pot',c,b,c[2],0,[0,1,2,3][k%4],0,drop=c[2]+.053,safe=1.22,outshift=offset*(1-2*r))
        else:yield from super().perform(P,k)
class Try(Option,Skills):pass
