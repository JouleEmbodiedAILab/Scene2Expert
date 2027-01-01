"""Paired closed-loop development episodes in original LIBERO only."""
from s2e_search_initial_motions import *
from s2e_wrist_projection import Closed
def cases(a):
    suite,i,part,blocks,n,seed,reg,mode,which=a
    base=seed+suite*100000+i*1000
    e=open_scene(suite,i,base+part);rows=[]
    dpath=DATA/JOB;archive=dpath/f'{suite}_{i}_{part}.zip'
    try:
        with zipfile.ZipFile(archive,'w',8,compresslevel=1)as zz:
            for t in range(part,n,blocks):
                sd=base+t;scale=[0.,0.,.84,1.18][t%4]
                rg=np.random.default_rng(sd+2723)
                o=reset_world(e,suite,i,sd,scale)
                gt,loc=extract(e,suite,i)
                images=[]
                def photo(im):
                    if t%2:
                        f=im.astype(float)/255
                        y=(f**rg.uniform(.65,1.50))*rg.uniform(.66,1.16)*rg.uniform(.8,1.21,3)
                        y+=rg.normal(0,rg.uniform(.012,.055),y.shape)
                        im=(y.clip(0,1)*255).astype(np.uint8)
                    images.append(im);return im
                cls=Closed
                if which!='base':
                    import importlib
                    cls=importlib.import_module('s2e_'+which).Policy
                p=cls(suite,i,reg,OUT,mode)
                res,tr=drive(e,feedback(o),p,CAP[suite],loc,True,photo)
                tr['sensor']=images
                stem=str(sd)
                buf=io.BytesIO();np.savez(buf,**tr);zz.writestr(stem+'.npz',buf.getvalue())
                res.update(s=suite,i=i,t=t,case=t%4,seed=sd,language=lang(suite,i),key=p.want,code=int(p.code),vision=p.db,
                    loc={n:float(np.linalg.norm(p.xy[n][:2]-gt[n][:2])*1000)for n in p.want},
                    obs={n:x.tolist()for n,x in p.xy.items()},source={n:x.tolist()for n,x in gt.items()},
                    end={n:x.tolist()for n,x in extract(e,suite,i)[0].items()},extra=p.extra,file=archive.name,stem=stem)
                rows.append(res)
        print(suite,i,part,sum(r['success'] for r in rows),len(rows),flush=True)
    finally:e.close()
    return rows
def setup():
    reg=regs();reg['eyes']=['initial_cnn_'+str(i)for i in range(7)]
    return reg
def bestchoice(name):
    rows=json.loads((OUT/(name+'.json')).read_text())['rows'];choices={}
    for t in sorted(set(10*r['s']+r['i'] for r in rows)):
        q=[r for r in rows if 10*r['s']+r['i']==t]
        def rank(k):
            group=[x for x in q if x['code']==k]
            return sum(x['success']for x in group)/len(group),-np.mean([x['n'] for x in group])
        choices[str(t)]=int(max(sorted(set(x['code']for x in q)),key=rank))
    return choices
def dev(seed,n,blocks,poolsize,which,mode,reg,ts):
    (DATA/JOB).mkdir(exist_ok=True)
    cfg=[(t//10,t%10,b,blocks,n,seed,reg,mode,which)for b in range(blocks)for t in ts]
    rows=[]
    with ProcessPoolExecutor(poolsize,mp_context=mp.get_context('fork'))as pool:
        for r in pool.map(cases,cfg):rows.extend(r)
    (OUT/(JOB+'.json')).write_text(json.dumps(dict(reg=reg,which=which,mode=mode,rows=rows,folder=str(DATA/JOB))))
    for s in range(4):
        print('suite',s,[sum(r['success'] for r in rows if r['s']==s and r['i']==i)for i in range(10)])
    print('done',sum(r['success'] for r in rows),len(rows))
if __name__=='__main__':
    seed,n,blocks,nw=map(int,sys.argv[1:5]);which,mode,src=sys.argv[5:8]
    reg=setup()
    if src.startswith('search_grid'):reg['best']=bestchoice(src)
    else:reg.update(json.loads((OUT/(src+'.json')).read_text())['reg'])
    dev(seed,n,blocks,nw,which,mode,reg,[int(t)for t in sys.argv[8:]]or list(range(40)))
