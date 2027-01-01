"""Fork the source simulator after a physical miss. Prefix and forced error saved separately."""
from s2e_search_initial_motions import *
from s2e_transfer_geometry import Space
from s2e_inclined_grasps import retry,inputs
from collections import Counter
class Halt(Exception):pass
class Prefix(Space,Skills):
    def take(self,kind,a,b,base,plane,j,style,**kw):
        name=next((n for n in self.want if self.P[n] is a),None)
        if name is None:raise ValueError('unbound object')
        self.item=name
        self.desc=(kind,a,b,base,plane,j,style,kw)
        self.first=len(self.evs)
        if self.role==self.force:a=a+np.r_[self.offset,0.]
        yield from super().take(kind,a,b,base,plane,j,style,**kw)
    def go(self,stage,*args,**kw):
        yield from super().go(stage,*args,**kw)
        if stage=='lift' and self.gap<.004:
            self.miss=True;raise Halt()
    def attempt(self,k):
        self.miss=False
        try:yield from self.perform(self.P,k)
        except Halt:pass
def put(z,name,ar):
    b=io.BytesIO();np.savez(b,**ar);z.writestr(name,b.getvalue())
def collect(cfg):
    s,i,n,part,parts,K,offset=cfg
    reg=regs();data=json.load(open(OUT/'motion_priors.json'))['reg']
    sd0=offset+1000000*s+i*5000
    e=open_scene(s,i,sd0+part);res=[];count=Counter()
    folder=DATA/JOB;f=folder/f'{s}_{i}_{part}.zip'
    try:
        with zipfile.ZipFile(f,'w',8,compresslevel=1) as zz:
            for t in range(part,n,parts):
                sd=sd0+t;rg=np.random.default_rng(sd+42)
                o=reset_world(e,s,i,sd,[0.,.48,.89,1.22][t%4])
                p=Skills(s,i,reg);p.role=-1;p.plan=p.go('survey',view(s,i,reg),limit=35)
                st,ar=drive(e,feedback(o),p,36,{})
                P,loc=extract(e,s,i)
                for nm in P:P[nm][:2]+=rg.normal(0,rg.uniform(.0005,.003),2)
                q=Prefix(s,i,reg);q.P=P;q.force=int(rg.choice([-1,0,1],p=[.91,.04,.05]))
                delta=rg.normal(size=2);q.offset=delta/np.linalg.norm(delta)*rg.uniform(.026,.058)
                k=int(data['best'][str(10*s+i)])
                if rg.random()<.25:k=int(rg.integers(0,16))
                q.plan=q.attempt(k)
                v,pre=drive(e,ar['proprio'][-1],q,CAP[s]-st['n'],loc)
                if not q.miss or q.desc[0]!='pack':continue
                if np.abs(q.desc[1][:2]).max()>.48:continue
                name=q.item;role=q.role
                kind,a,b,base,plane,j,style,kw=q.desc
                step=st['n']+v['n']
                fresh=Skills(s,i,reg);fresh.role=role;fresh.plan=fresh.go('rescan',view(s,i,reg),limit=28)
                scan,see=drive(e,pre['proprio'][-1],fresh,29,loc)
                left=CAP[s]-step-scan['n']
                if left<70:continue
                truth,_=extract(e,s,i)
                new=a.copy();new[:2]=truth[name][:2]+rg.normal(0,.002,2)
                start=see['proprio'][-1]
                feats=inputs(kind,new,b,base,j,style,role,q.evs[q.first:],left)
                ar.update({f'prefix_{key}':v for key,v in pre.items()})
                ar.update({f'scan_{key}':v for key,v in see.items()})
                put(zz,f'{sd}_context.npz',ar)
                count[role]+=1
                for candidate in range(K):
                    stem=f'{sd}_{candidate}';temp=folder/stem
                    pid=os.fork()
                    if not pid:
                        try:
                            m=Skills(s,i,reg);m.role=role
                            m.plan=retry(m,kind,new,b,base,plane,j,style,kw,candidate)
                            info,trace=drive(e,start,m,left,loc)
                            channel=CHANNELS[m.g].index(name)
                            pos=trace['truth'][-1][channel]
                            held=bool(m.gap and m.gap>.004)
                            err=float(np.linalg.norm(pos[:2]-b[:2]))
                            stable=bool(held and err<.079 and abs(pos[2]-b[2])<.169 and any(u[1]=='release'for u in m.evs))
                            success=bool(info['success'] or (not role and stable))
                            info.update(s=s,i=i,seed=sd,case=t,role=role,code=candidate,first=k,item=name,kind=kind,contact=held,
                                subgoal=success,dist=err,end=pos.tolist(),reobs=new.tolist(),init=a.tolist(),target=b.tolist(),x=feats.tolist(),left=left,
                                injected=q.force==role,offset=q.offset.tolist(),prefix=q.evs,stem=stem,file=f.name)
                            save(temp.with_suffix('.npz'),trace)
                            temp.with_suffix('.json').write_text(json.dumps(info))
                            os._exit(0)
                        except BaseException:
                            traceback.print_exc();os._exit(3)
                    if os.waitpid(pid,0)[1]:raise RuntimeError(stem)
                    res.append(json.loads(temp.with_suffix('.json').read_text()))
                    zz.write(temp.with_suffix('.npz'),stem+'.npz')
                    temp.with_suffix('.npz').unlink();temp.with_suffix('.json').unlink()
                if sum(count.values())%3==1:print(i,part,t,count,len(res),sum(x['subgoal']for x in res),flush=True)
    finally:e.close()
    return res
if __name__=='__main__':
    n,parts,K,workers,offset=map(int,sys.argv[1:6])
    (DATA/JOB).mkdir(exist_ok=True)
    cfg=[(3,i,n,h,parts,K,offset)for h in range(parts)for i in (4,5,6,8)]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:res=sum(pool.map(collect,cfg),[])
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(rows=res,folder=str(DATA/JOB))))
    print(len(set(r['seed']for r in res)),len(res),sum(r['subgoal']for r in res))
