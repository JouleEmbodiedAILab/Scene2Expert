from s2e_fit_extended_ranker import *
if __name__=='__main__':
    m=json.load(open(F/(sys.argv[1]+'.json')))
    q=json.load(open(F/(sys.argv[2]+'.json')))['rows']
    z=defaultdict(list)
    for e in q:z[e['seed']].append(e)
    X=[];Y=[];S=[];T=[]
    for sd,b in z.items():
        r=b[0];t=r['s']*10+r['i']
        X.append(np.r_[features(t,r['obs']),gfeatures(t,r['prefix'],0)[41:]])
        y=np.zeros(12)
        for v in b:y[v['code']]=float(v['success'])
        S.append(sd);T.append(t);Y.append(y)
    X,Y,S,T=map(np.array,[X,Y,S,T])
    if len(X):
        i=(S%4==1)
        v=fit(X[~i],Y[~i],410,hidden=(64,32))
        win=[r[np.argmax(mlp(v,x))]for x,r in zip(X[i],Y[i])]
        m['recovery']=dict(source=sys.argv[2],parents=len(X),branches=len(q),possible=int((Y.max(1)>0).sum()),won=int(Y.sum()),validation=[len(win),int(sum(win)),int(Y[i].max(1).sum())],groups={str(t):[int((T==t).sum()),int(Y[T==t].max(1).sum())]for t in set(T)})
        m['reg']['recover']=fit(X,Y,480,hidden=(64,32))
    (F/(J+'.json')).write_text(json.dumps(m));print(m['recovery'])
