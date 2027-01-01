"""Fork on the live generator boundary so the inherited continuation is identical."""
from s2e_collect_regrasps import *
from s2e_edge_contact_policy import Policy
from s2e_insertion_feedback import state,adjust
class Pause(Policy):
    def press(self,p,travel,q):
        x=state(self,p,travel,q)
        if x is not None and not hasattr(self,'x'):
            self.x=x;self.basis=np.r_[p,travel,q.as_quat()]
            yield 'pause'
            p,travel,q=adjust(p,travel,q,self.candidate)
        yield from super().press(p,travel,q)
    def step(self,*a):
        y=super().step(*a)
        if isinstance(y,str):
            self.index-=1;return None
        return y
def run(cfg):
    part,blocks,n,K,offset=cfg
    s,i=3,2
    reg=regs();reg.update(json.load(open(OUT/'visual_registry.json'))['reg'])
    e=open_scene(s,i,offset+part);res=[]
    folder=DATA/JOB;f=folder/f'{s}_{i}_{part}.zip'
    try:
        with zipfile.ZipFile(f,'w',8,compresslevel=1)as zz:
            for t in range(part,n,blocks):
                sd=offset+t;rg=np.random.default_rng(sd+42)
                o=reset_world(e,s,i,sd,[0.,.33,.79,1.21][t%4])
                gt,loc=extract(e,s,i)
                p=Pause(s,i,reg,OUT,'repair')
                pre,ar=drive(e,feedback(o),p,CAP[s],loc)
                if not hasattr(p,'x') or p.stop:continue
                put(zz,str(sd)+'_context.npz',ar)
                for k in range(K):
                    stem=f'{sd}_{k}';temp=folder/stem
                    pid=os.fork()
                    if not pid:
                        try:
                            p.candidate=k
                            info,tr=drive(e,ar['proprio'][-1],p,CAP[s]-pre['n'],loc)
                            info.update(s=s,i=i,seed=sd,case=t,code=k,x=p.x.tolist(),base=p.basis.tolist(),left=CAP[s]-pre['n'],
                                prefix=pre['n'],vision=p.db,stem=stem,file=f.name)
                            save(temp.with_suffix('.npz'),tr)
                            temp.with_suffix('.json').write_text(json.dumps(info))
                            os._exit(0)
                        except BaseException:
                            traceback.print_exc();os._exit(3)
                    if os.waitpid(pid,0)[1]:raise RuntimeError(stem)
                    res.append(json.loads(temp.with_suffix('.json').read_text()))
                    zz.write(temp.with_suffix('.npz'),stem+'.npz')
                    temp.with_suffix('.npz').unlink();temp.with_suffix('.json').unlink()
                print(part,t,len(res),sum(r['success']for r in res),flush=True)
    finally:e.close()
    return res
if __name__=='__main__':
    n,parts,K,offset=map(int,sys.argv[1:])
    (DATA/JOB).mkdir(exist_ok=True)
    cfg=[(h,parts,n,K,offset)for h in range(parts)]
    with ProcessPoolExecutor(parts,mp_context=mp.get_context('fork'))as pool:res=sum(pool.map(run,cfg),[])
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(rows=res,folder=str(DATA/JOB))))
    print(len(set(r['seed']for r in res)),len(res),sum(r['success']for r in res))
