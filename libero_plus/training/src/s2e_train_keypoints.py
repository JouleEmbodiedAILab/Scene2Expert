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
        a=[];b=[];z=[]
        for row in meta['rows']:
            if row[2]!=split:continue
            with np.load(Path('samples')/row[0])as d:
                a.append(d['rgb']); b.append(d['uv']);z.append(d['xyz'][:,:,2])
        return (torch.as_tensor(np.concatenate(a),device=dev).permute(0,3,1,2),
                torch.as_tensor(np.concatenate(b),dtype=torch.float32,device=dev),np.concatenate(z))
    x,t,z=load(0);xv,tv,_=load(1)
    print('loaded',x.shape,xv.shape,torch.cuda.get_device_name(),flush=True)
    m=Eye().to(dev,memory_format=torch.channels_last)
    params=sum(k.numel()for k in m.parameters())
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.055,cycle_momentum=False)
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
        ck=dict(weights=m.state_dict(),names=meta['names'],z=np.nan_to_num(np.nanmedian(z,axis=0)).tolist(),steps=step,seed=seed,source=input_run,parameters=params)
        pp=out/(job+'.pt');tmp=pp.with_suffix('.part')
        torch.save(ck,tmp);tmp.replace(pp)
        (out/(job+'.json')).write_text(json.dumps(dict(metrics=history,steps=step,seed=seed,photo=photo,spatial=spatial,params=params,keypoint_heights_m=ck['z'],torch=torch.__version__,device=torch.cuda.get_device_name(),source=input_run)))
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(B,),device=dev)
        a=x[idx].float()/255.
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
            a=torch.where(level>0,a,x[idx].float()/255.)
        with torch.autocast('cuda',torch.bfloat16):
            h=m((a.clamp(0,1)*2-1).contiguous(memory_format=torch.channels_last))
        h=h.float()
        mask=torch.isfinite(b[:,:,:1]).unsqueeze(-1) if spatial else 1
        loss=(mask*F.binary_cross_entropy_with_logits(h,target,reduction='none')*(.01+(h.sigmoid()-target).square()+1.3*target)).sum()/(B*(2 if spatial else 7))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
        if step in (400,1200,2400,steps):metrics()
if __name__=='__main__':fit()
