"""Generate the first set of motions in the candidate library.

Positions are expressed in world metres and offsets use the same axes.
The program combines measured locations with calibrated clearances and
contact poses. The motion ranker selects a candidate before the servo
begins tracking its sequence of targets."""

from s2e_task_roles import *
class Space:
    def press(self,p,travel,q):
        pre=p+[0,-.072,0]
        yield from self.go('align_face',pre+[0,0,.157],q,1,limit=48)
        yield from self.go('align_low',pre,q,1,limit=32)
        yield from self.go('press',p+[0,travel,0],q,1,cap=.48,limit=52)
    def sweep(self,a,b,k):
        d=b[:2]-a[:2];d=d/np.linalg.norm(d)
        perp=np.array([d[1],-d[0]])
        h=a[2]+[.006,.013,.003,.009][k//4%4]
        back=[.079,.069,.085,.074][k%4]
        shift=perp*[0,.008,-.009,.016][k%4]
        angle=[-.83,-.46,-1.18,-.18][k//4%4]
        q=ori(np.arctan2(-d[0],d[1]),0,angle)
        start=z(a[:2]-back*d+shift,h)
        yield from self.go('behind',start+[0,0,.13],q,1)
        yield from self.go('touch',start,q,1,cap=.56)
        yield from self.go('push',z(b[:2]-[.061,.044,.076,.028][k//4%4]*d+shift,h),q,1,cap=[.46,.29][k//16%2],limit=68)
    def stow(self,a,b,k):
        j=[4,12,5,3,13,11,2,6][k%8]
        d,h,q=parameter('mug',j,a,a[2],0);u=a[:2]+d
        yield from self.go('over',z(u,h+.133),q)
        yield from self.go('descend',z(u,h),q,cap=.57,eps=.003)
        yield from self.go('grip',z(u,h),q,1,hold=11)
        yield from self.go('lift',z(u,h+.120),q,1,cap=.65)
        qout=R.from_euler('x',[.34,.08,.65,.46][k//8%4])*q
        pos=z(b[:2]+d,b[2]-.102)
        yield from self.go('insert',pos+[0,-.185,.013],qout,1)
        yield from self.go('lower',pos,qout,1,cap=.52,limit=30)
        end=self.v[:3].copy()
        yield from self.go('release',end,qout,hold=9)
        yield from self.go('retract',end+[0,-.13,.044],qout)
        yield from self.press(b+[0,-.18,-.117],.162,ori(0,0,1.46))
        yield from self.go('back',b+[0,-.248,-.104],ori(0,0,1.46),1)
        self.role=1
        yield from self.close_door(b,k)
        yield from self.press(b+[.094,-.174,-.07],.10,ori(0,0,1.29))
    def perform(self,P,k):
        self.code=k;self.role=0
        t=10*self.s+self.i
        X=[P[n]for n in self.want];a=X[0];b=X[-1]
        if t==21:
            end=yield from self.drawer(a,[0,4,8,1][k//8%4],True)
            self.role=1
            j=[0,1,2,7,8,9,10,15][k%8]
            yield from self.take('rim',b,end,b[2],0,j,0,drop=a[2]+.055,safe=a[2]+.154,outshift=[0,-.072])
        elif t==22:yield from self.sweep(a,b+[.21,0.,0.],k)
        elif t==31:
            j=[0,2,4,6,8,10,12,14][k%8]
            yield from self.take('rim',a,b,a[2],0,j,0,drop=b[2]+.065,safe=b[2]+.235,outshift=[0,.085])
            self.role=1
            yield from self.press(b+[0,0,.003],.17,ori(0,0,[1.42,1.24,1.57,.97][k//8%4]))
        elif t==32:yield from self.stow(a,b,k)
        elif t in (34,35,36):
            axis=np.array([[0,.032],[.032,0],[0,-.028],[-.025,0]][k//4%4])
            for r in range(2):
                self.role=r
                ii=(r+k//16)%2
                n=self.want[ii];h=self.reg['height'][n]+.4365
                j=[0,1,2,0][k%4]
                yield from self.take('pack',X[ii],b,h,0,j,[0,0,0,1][k%4],drop=h+.166,safe=.715,outshift=(1-2*r)*axis)
        elif t==38:
            j=[2,10,6,14,0,8,4,12][k%8]
            yield from self.take('white',a,b,a[2],0,j,0,drop=a[2]+.058,safe=.671)
            self.role=1
            yield from self.take('pack',X[1],b,.463,0,k//8%2,0,drop=.521,safe=.671,outshift=[0,[.106,.095,.119,.10][k//8%4]])
        else:yield from super().perform(P,k)
class Search(Space,Skills):pass
