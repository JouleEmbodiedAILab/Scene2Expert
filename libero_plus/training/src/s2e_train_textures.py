"""Heatmaps for item identity and position. The detector has no category-dependent spatial anchors."""
import sys,os,time,json
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
def block(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
def grid(h):
    y,x=torch.meshgrid(torch.arange(h,dtype=torch.float32),torch.arange(h,dtype=torch.float32),indexing='ij')
    return torch.stack([x,y],-1)
class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        self.lo=nn.Sequential(block(3,16,2),block(16,24),block(24,24))
        self.mid=nn.Sequential(block(24,40,2),block(40,40),block(40,40))
        self.hi=nn.Sequential(block(40,64,2),block(64,64),block(64,64),block(64,64))
        self.fuse=nn.Sequential(block(104,40),block(40,32))
        self.out=nn.Sequential(block(58,32),block(32,24),nn.Conv2d(24,11,1))
        self.register_buffer('coord',grid(64).permute(2,0,1)[None]/31.5-1,persistent=False)
        nn.init.constant_(self.out[-1].bias,-4.)
    def forward(self,x):
        a=self.lo(x);b=self.mid(a);c=self.hi(b)
        b=self.fuse(torch.cat([b,F.interpolate(c,scale_factor=2,mode='nearest')],1))
        return self.out(torch.cat([a,F.interpolate(b,scale_factor=2,mode='nearest'),self.coord.expand(x.shape[0],-1,-1,-1).to(a.dtype)],1))
def decode(z):
    heat=z.float().sigmoid().flatten(2)
    y=grid(64).to(z.device).view(1,1,-1,2)
    c,ind=heat.max(-1)
    d2=((y-y[0,0][ind].unsqueeze(-2))**2).sum(-1)
    w=heat.square()*(d2<8)
    uv=(w.unsqueeze(-1)*y).sum(-2)/w.sum(-1,keepdim=True).clamp_min(1e-7)
    return uv*2+.5,c
def surface_render(a,surface,coord):
    B=len(a);dev=a.device
    def rand(n=1):
        return torch.rand((B,n,1,1),device=dev)
    def field(h,w,n=1):
        return F.interpolate(torch.rand(B,n,h,w,device=dev),size=(128,128),mode='bilinear',align_corners=False)-.5
    # Randomly textured planes with color, shadows, anisotropy and different spatial frequencies.
    r=rand(17);angle=r[:,0:1]*6.283
    u,v=coord[:,0:1],coord[:,1:2]
    x=(u*angle.cos()+v*angle.sin()+r[:,1:2]*1.8)/(1+(r[:,2:3]-.5)*v*.73)
    y=-u*angle.sin()+v*angle.cos()+r[:,3:4]*2
    size=1.6*torch.exp(3.15*r[:,4:5]);xx=x*size;yy=y*size*(.54+r[:,5:6]*2.0)
    cloud=field(4,4)*1.2+field(11,11)*.61+field(25,25)*.38+field(65,65)*.22
    grain=field(123,4)*1.3+field(87,12)*.34
    mode=(r[:,6:7]*9).long()
    tone=cloud
    for i,w in enumerate([grain,torch.sin(xx*3+cloud*5)*.42,((xx.floor()+yy.floor())%2)-.5,
            (xx.sin()*yy.cos()).sign()*.4,((xx.frac()**2+yy.frac()**2)<.12).float()-.25,
            ((xx*1.8+cloud).sin()*yy.sin())*.5,torch.sin(1.32*xx+2*cloud+.4*grain)*.42,
            cloud*.52+grain*.55]):
        tone=torch.where(mode==i,w,tone)
    tone=(.5+tone*(.15+1.6*r[:,7:8])).clamp(0,1)
    c0=rand(3);c1=rand(3)
    paint=c0+(c1-c0)*tone
    paint=paint*(.65+.55*r[:,8:9])
    paint=torch.where(r[:,9:10]<.42,paint.mean(1,keepdim=True)*.87+paint*.13,paint)
    paint=paint+field(33,33,3)*r[:,10:11]*.42+torch.randn_like(a)*r[:,11:12]**2*.115
    # Keep some real shading from the base plane, including cast shadows.
    lum=a.mean(1,keepdim=True)
    paint=paint*(1+(lum-F.avg_pool2d(lum,9,1,4,count_include_pad=False))*.45)
    mask=surface[:,None].float()
    blend=torch.where(r[:,12:13]<.48,mask,mask*.41+.59*F.avg_pool2d(mask,3,1,1,count_include_pad=False))
    strength=torch.where(r[:,13:14]<.22,0.,.52+.48*torch.sqrt(r[:,14:15]))
    return (a+(paint.clamp(0,1)-a)*blend*strength).clamp(0,1)
def fit():
    photo=int(sys.argv[4]);spatial=int(sys.argv[5]);srcdir=Path('samples')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    input_run,steps,seed=sys.argv[1:4];steps=int(steps);seed=int(seed)
    torch.manual_seed(seed);np.random.seed(seed)
    job=os.environ['SCENE2EXPERT_JOB'];out=Path('out')
    manifest=out/(input_run+'.json')
    for _ in range(1550):
        if manifest.exists():break
        time.sleep(2)
    meta=json.loads(manifest.read_text());dev='cuda'
    def load(split):
        a=[];b=[];z=[];masks=[]
        for row in meta['rows']:
            if row[2]!=split:continue
            with np.load(Path('samples')/row[0])as d:
                masks.append(d['surface']);a.append(d['rgb']); b.append(d['uv']);z.append(d['xyz'][:,:,2])
        return (torch.as_tensor(np.concatenate(a),device=dev).permute(0,3,1,2),
                torch.as_tensor(np.concatenate(b),dtype=torch.float32,device=dev),np.concatenate(z),torch.as_tensor(np.concatenate(masks),device=dev))
    x,t,z,surface=load(0);xv,tv,_,_=load(1)
    coord=grid(128).to(dev).permute(2,0,1)[None]/63.5-1
    print('loaded',x.shape,xv.shape,torch.cuda.get_device_name(),flush=True)
    m=Eye().to(dev,memory_format=torch.channels_last)
    source='initial_cnn_'+input_run[-1]
    ck0=torch.load(out/(source+'.pt'),map_location='cpu',weights_only=True)
    m.load_state_dict(ck0['weights'])
    params=sum(k.numel()for k in m.parameters())
    opt=torch.optim.AdamW(m.parameters(),lr=.00085,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.00085,steps,pct_start=.055,cycle_momentum=False)
    g=grid(64).to(dev)[None,None]
    B=80
    tic=time.time();history=[]
    @torch.no_grad()
    def metrics():
        m.eval()
        uv=[];cf=[]
        for q in xv.split(96):
            with torch.autocast('cuda',torch.bfloat16):heat=m(q.float()/127.5-1.)
            p,c=decode(heat)
            uv.append(p);cf.append(c)
        pred=torch.cat(uv);con=torch.cat(cf)
        err=(pred-tv).norm(dim=2)
        valid=((tv>5)&(tv<122)).all(-1)
        r={}
        for name,sl in [('items',slice(0,10)),('container',slice(10,11))]:
            ind=valid[:,sl];u=err[:,sl][ind];v=con[:,sl][ind]
            if not u.numel():continue
            r[name]=[int(u.numel()),round(u.median().item(),3),round(u.quantile(.9).item(),3),round((u<2).float().mean().item(),4),round(v.median().item(),3)]
        history.append([step,r]);m.train()
        print('step',step,'metrics',r,'s',round(time.time()-tic,2),flush=True)
        ck=dict(weights=m.state_dict(),names=meta['names'],z=ck0['z'],steps=step,seed=seed,source=input_run,parameters=params)
        pp=out/(job+'.pt');tmp=pp.with_suffix('.part')
        torch.save(ck,tmp);tmp.replace(pp)
        (out/(job+'.json')).write_text(json.dumps(dict(metrics=history,steps=step,seed=seed,photo=photo,spatial=spatial,params=params,keypoint_heights_m=ck['z'],torch=torch.__version__,device=torch.cuda.get_device_name(),source=input_run,base=source,mask=float(surface.float().mean()))))
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(B,),device=dev)
        a=surface_render(x[idx].float()/255.,surface[idx],coord)
        base=a
        b=(t[idx]-.5)*.5
        target=torch.exp(-.5*((b[:,:,None,None,:]-g)**2).sum(-1)/.86**2).nan_to_num(0.)
        r=torch.rand(B,11,1,1,device=dev)
        # Per-image exposure, illuminant, contrast, noise and mild desaturation.
        level=(r[:,0:1]>.16).float()*photo
        a=a*(1+level*((r[:,1:4]-.5)*.37+(r[:,4:5]-.5)*.63))
        a=a+level*(r[:,5:6]-.5)*.10
        a=a+level*r[:,6:7].pow(3)*.085*torch.randn_like(a)
        a=a*(1-level*r[:,7:8]*.28)+a.mean(1,keepdim=True)*(level*r[:,7:8]*.28)
        if photo>1:
            v=torch.rand((B,8,1,1),device=dev)
            shine=F.interpolate(torch.rand((B,1,4,4),device=dev)-.5,(128,128),mode='bicubic',align_corners=False)
            a=(a.clamp(.001,1)**(.62+.90*v[:,0:1]))*(1+shine*(v[:,1:2]-.5)*1.10)
            a=torch.where(v[:,2:3]<.12,F.avg_pool2d(a,3,1,1),a)
            a=torch.where(v[:,3:4]<.14,a+(torch.rand_like(a)-.5)*.12,a)
            a=torch.where(v[:,4:5]<.13,torch.floor(a*20+.5)/20,a)
            a=torch.where(level>0,a,base)
        with torch.autocast('cuda',torch.bfloat16):
            h=m((a.clamp(0,1)*2-1).contiguous(memory_format=torch.channels_last))
        h=h.float()
        mask=torch.isfinite(b[:,:,:1]).unsqueeze(-1) if spatial else 1
        loss=(mask*F.binary_cross_entropy_with_logits(h,target,reduction='none')*(.01+(h.sigmoid()-target).square()+1.3*target)).sum()/(B*(2 if spatial else 7))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
        if step in (400,1200,2400,steps):metrics()
if __name__=='__main__':fit()
