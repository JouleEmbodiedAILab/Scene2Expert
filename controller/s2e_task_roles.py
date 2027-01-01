"""Bind the objects and destinations used by each task program.

Channel order matters for the motion features. Keep each role bound to
its requested visual channel throughout the episode. A later observation
can update a position without changing the instruction or the role order.
The survey pose determines where the first wrist image is acquired."""

from s2e_servo import *
CAP=[280,220,300,520]
def requirements(s,i):
    if s==0:return [CHANNELS[0][i],'basket']
    if s==1:return [CHANNELS[1][i],'plate']
    t=['mid_handle','top_handle akita_black_bowl','plate burner','akita_black_bowl plate','akita_black_bowl burner','akita_black_bowl wooden_cabinet','cream_cheese akita_black_bowl','wine_bottle wine_rack','wine_bottle wooden_cabinet','switch',
       'switch moka_pot burner','akita_black_bowl low_handle','white_yellow_mug microwave','moka_pot moka_pot_2 burner','alphabet_soup cream_cheese basket','alphabet_soup tomato_sauce basket','cream_cheese butter basket','porcelain_mug white_yellow_mug plate plate_2','porcelain_mug chocolate_pudding plate','black_book desk_caddy']
    return t[i+10*(s-2)].split()
def view(s,i,reg):
    if s==1:return reg['rim'][i]['view']
    g=group(s,i)
    return VIEWS[g][1 if (s==2 and i==9) or (s==3 and i in (1,2)) else 0]
def choose_params(kind,k,prior):
    if k==0:return prior,0
    if kind in ('rim','white','mug'):
        return ((k-1)%16),[0,1,2,5][(k//16)%4]
    if kind=='pot':return (k-1)%32,(k//16)%2
    if kind=='book':return (k-1)%16,(k//16)%2
    return [0,0,0,0,1,1,2,2,3,3,4,5,6,7,8,9,11,13,14,16,18,19,20,22,24,25,30,4,5,0,1,3][(k-1)%32],(k-1)%8
class Skills(Motion):
    def __init__(self,s,i,reg):
        super().__init__()
        self.s=s;self.i=i;self.reg=reg;self.g=group(s,i);self.want=requirements(s,i)
    def turn(self,a,k):
        height=[.927,.933,.922,.940][k%4]
        theta=[0.,np.pi/2,-.12,-.7][(k//4)%4]
        p=z(a,height)
        yield from self.go('over_switch',z(p,height+.115),ori(theta))
        yield from self.go('reach_switch',p,ori(theta),cap=.62,eps=.003)
        yield from self.go('grip_switch',p,ori(theta),1,hold=10)
        yield from self.go('turn',p,ori(theta+1.28),1,cap=.35,eps=.004,limit=25)
        yield from self.go('ungrip',p,ori(theta+1.28),hold=6)
        yield from self.go('clear',z(p,height+.105),ori(theta+1.28),limit=19)
    def drawer(self,a,k,middle=False):
        # Pull along the calibrated drawer axis.
        h=a[2]+[0,.006,-.006,.010][k%4];y=a[1]
        if middle:
            angle=[-1.35,-1.57,-1.13,-.87][k//4%4]
            q=ori(0,0,angle)
            p=z(a,h)
            yield from self.go('face_drawer',p+[0,.12,.13],q,limit=36)
            yield from self.go('level',p+[0,.1,0],q,limit=28)
            yield from self.go('approach_handle',p,q,cap=.48,eps=.003)
        else:
            q=ori(0,0,[-.1,-.40,-.73,0][k//4%4])
            p=z(a,h)
            yield from self.go('face_drawer',p+[0,.03,.133],q)
            yield from self.go('approach_handle',p,q,cap=.54,eps=.004,limit=27)
        yield from self.go('grip_handle',p,q,1,hold=9)
        length=[.158,.142,.126,.17][k//4%4]
        yield from self.go('pull',p+[0,length,0],q,1,cap=.48,eps=.006,limit=33)
        end=self.v[:3].copy()
        yield from self.go('ungrip',end,q,hold=7)
        yield from self.go('clear',end+[0,0,.1],q,limit=16)
        return end
    def push(self,a,b,k):
        d=b[:2]-a[:2];d=d/max(.001,np.linalg.norm(d))
        height=a[2]+[.004,.012,.018,-.002][k%4]
        start=z(a[:2]-.115*d,height)
        dest=z(b[:2]-[.086,.07,.058,.046][k//4%4]*d,height)
        yaw=np.arctan2(d[1],d[0])
        q=ori(wrap(yaw))
        yield from self.go('behind',start+[0,0,.129],q,1)
        yield from self.go('touch',start,q,1,cap=.68)
        yield from self.go('push',dest,q,1,cap=.42,limit=66)
    def close_door(self,a,k):
        hinge=a[:2]+[-.1725,-.088]
        r=[.227,.268,.29,.208][k%4];h=1.03
        start=z(hinge+[-.127,-r],h)
        yield from self.go('door_clear',z(start,1.234))
        yield from self.go('door_meet',start,DOWN,1,cap=.77)
        for angle in [-1.58,-1.18,-.78,-.38,-.04]:
            yield from self.go('swing',z(hinge+r*np.array([np.cos(angle),np.sin(angle)]),h),DOWN,1,cap=.55,eps=.022,limit=17)
    def perform(self,P,k):
        s,i=self.s,self.i;self.code=k;self.role=0
        def put(kind,a,b,base,dh,prior=0,kk=None,**opts):
            j,style=choose_params(kind,k if kk is None else kk,prior)
            hh=base+grasp(kind,j,base)[1]-base
            return self.take(kind,a,b,base,0,j,style,drop=hh+dh,**opts)
        X=[P[n]for n in self.want];a=X[0];b=X[-1]
        if s==0:
            h=self.reg['height'][self.want[0]]
            yield from put('pack',a,b,h,.17,safe=.296);return
        if s==1:
            cfg=self.reg['rim'][i]
            ds=np.asarray(cfg['delta'])
            j=int(np.rint(np.arctan2(-ds[0],ds[1])*4/np.pi))%8+(8 if cfg['dz']>.005 else 0)
            yield from put('rim',a,b,a[2],b[2]-a[2]+.052,prior=j,safe=min(max(a[2]+.142,b[2]+.24),1.357));return
        if s==2:
            if i==0:yield from self.drawer(a,k,True)
            elif i==1:
                end=yield from self.drawer(a,k)
                self.role=1
                dest=z(end[:2]+[.0,-.061],1.07)
                yield from put('rim',b,dest,b[2],1.139-b[2],prior=10,safe=1.255)
            elif i==2:yield from self.push(a,b+[.205,0.,0.],k)
            elif i in (3,4,5):
                yield from put('rim',a,b,a[2],[.06,.08,.285][i-3],prior=10,safe=1.26 if i==5 else 1.133)
            elif i==6:yield from put('pack',a,b,a[2],.070,safe=1.118)
            elif i in (7,8):
                yield from put('wine',a,b,a[2],.278 if i==7 else .276,safe=1.345,outshift=[0,.079 if i==7 else 0])
            elif i==9:yield from self.turn(a,k)
            return
        if i==0:
            yield from self.turn(a,k%16)
            self.role=1;yield from put('pot',X[1],b,X[1][2],.067,prior=0,safe=1.177)
        elif i==1:
            dest=b+[0,.102,0]
            yield from put('rim',a,dest,a[2],.089,prior=10,safe=1.214)
            self.role=1
            yield from self.go('close_over',z(b[:2]+[0,-.05],1.11),DOWN,1)
            yield from self.go('close_touch',z(b[:2]+[0,-.05],.961),DOWN,1)
            yield from self.go('press',z(b[:2]+[0,.17],.961),DOWN,1,cap=.52,limit=42)
        elif i==2:
            yield from put('mug',a,b,a[2],.055,prior=10,safe=1.18,approach=np.array([0,-.17,.015]))
            self.role=1;yield from self.close_door(b,k)
        elif i==3:
            for t,c in enumerate(X[:2]):
                self.role=t
                yield from put('pot',c,b,c[2],.066,prior=0,safe=1.214,outshift=[.047*(1-2*t),0])
        elif i in (4,5,6):
            for t,c in enumerate(X[:2]):
                self.role=t;n=self.want[t];h=self.reg['height'][n]+.4365
                yield from put('pack',c,b,h,.17,safe=.737,outshift=[.057*(1-2*t),0])
        elif i in (7,8):
            yield from put('white',a,X[2],a[2],.06,prior=10,safe=.671)
            self.role=1
            if i==7:yield from put('mug',X[1],X[3],X[1][2],.057,prior=10,safe=.663)
            else:yield from put('pack',X[1],b,.463,.062,safe=.671,outshift=[0,.177])
        elif i==9:
            yield from put('book',a,b,a[2],.07,prior=0,safe=1.248,outshift=[-.034,0],exit_yaw=-.80)
