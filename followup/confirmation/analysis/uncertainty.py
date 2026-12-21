"""Re-fit three arms under paired resampling within independent split roles."""
import os,sys,hashlib,json,math,time,csv
from pathlib import Path
here=Path(__file__).resolve().parent
from transport_widths import estimate,load_channel,stack,tier,table,emit,load,digest,read,sha
import numpy as np
from threadpoolctl import threadpool_limits
def resample(ids,cuts,rng):
    return np.concatenate([rng.choice(ids[a:b],b-a,replace=True) for a,b in zip(cuts[:-1],cuts[1:])])
def calc(a,n):
    path=tier(n)
    x,y,u=stack(a,n);q=a['data'];p=len(x)//2;m=len(q['X'])
    obs='mean_mSD'
    V={(int(z['trial']),int(z['model']),z['method']):z for z in read(path/'widths.csv') if z['model']==z['target'] and z['obs']==obs}
    methods=['k1_24k','full_12k','pu_12k']
    allrows=[];start=time.monotonic()
    for j in range(20):
        if len(sys.argv)==4 and j%int(sys.argv[3])!=int(sys.argv[2]):continue
        g=np.random.default_rng(4200200+173*j)
        sel=np.r_[g.permutation(p),p+g.permutation(p)];ix=g.permutation(m)
        cache=path/'resamples'/f'split{j:02}.json'
        key=sha(path/'verification.json')+sha(__file__)+sha(path/'widths.csv')
        if cache.is_file():
            z=load(cache);assert z['fingerprint']==key
            allrows+=z['rows'];continue
        rows=[]
        for k in range(11):
            seed=91460000+100*j+k
            r=np.random.default_rng(seed)
            v=resample(sel,[0,p//4,p//2,p,2*p],r) if k else sel
            t=resample(ix,[0,m//4,m],r) if k else ix
            for l in [p,2*p]:assert not np.intersect1d(v[:l//4],v[l//4:l]).size
            assert not np.intersect1d(t[:m//4],t[m//4:]).size
            for model in [0,1,2]:
                jobs=estimate(x[v],y[model][:,v,:],q['Y'][model,0,t],sel=methods,obslist=[obs])
                row=dict(split=j,rep=k,seed=seed if k else 0,model=model,sim=digest(u[v]),q=digest(q['uid'][t]))
                for arm,d in zip(['single','full','overlay'],jobs):
                    if not k:
                        old=V[j,model,d['method']]
                        for field in ['lo','hi','width']:assert abs(float(old[field])-d[field])<1e-8
                    row[arm]=d['width'];row[arm+'_lo']=d['lo'];row[arm+'_hi']=d['hi']
                row['full_gain']=row['single']-row['full'];row['overlay_gain']=row['single']-row['overlay']
                row['ratio']=row['overlay_gain']/row['full_gain'] if row['full_gain']>0 else None
                rows.append(row)
        emit(cache,dict(rows=rows,fingerprint=key));allrows+=rows
        print(j,len(allrows),round(time.monotonic()-start,1),flush=True)
    if len(sys.argv)==4:return
    assert len(allrows)==660
    table(path/'cluster_draws.csv',allrows)
    summ=[]
    for b in [False,True]:
        base=[v for v in allrows if v['model']==0 and bool(v['rep'])==b]
        for model in range(3):
            this=[v for v in allrows if v['model']==model and bool(v['rep'])==b]
            assert len(this)==len(base)==(200 if b else 20)
            assert [(v['sim'],v['q']) for v in this]==[(v['sim'],v['q']) for v in base]
            def avg(k):return np.mean([v[k] for v in this])
            pool=avg('overlay_gain')/avg('full_gain') if avg('full_gain')>0 else None
            v=dict(design='refit' if b else 'partition',model=model,count=len(this),single=avg('single'),full=avg('full'),overlay=avg('overlay'),retention=pool,nonpositive=sum(v['full_gain']<=0 for v in this))
            for field in ('ratio','full_gain','overlay_gain'):
                a=[i[field] for i in this if i[field] is not None]
                c=[i[field]-z[field] for i,z in zip(this,base) if i[field] is not None and z[field] is not None]
                for col,values in [(field,a),('change_'+field,c)]:
                    for l in [.025,.5,.975]:v[col+'_'+str(l)]=np.quantile(values,l) if values else None
            summ.append(v)
    table(path/'cluster_summary.csv',summ)
if __name__=='__main__':
    n=int(sys.argv[1])
    with threadpool_limits(1):calc(load_channel(n),n)
