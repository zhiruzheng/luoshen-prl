"""Additional diagnostic on the reviewer's four overlapping 1,500-event signal shards.
CEM of the substituted 15 percent only. Match on kinematics, never on h or detector y.
"""
from lab import *
import collections,itertools
select_version('release')
import run2_methods as R
pools=('zw180w','zw210w','hard')
dst=out/'03'/'kinematic'
def common(a,s):
    x=a['X'];p=x[:,1];eta=x[:,5];h=a['meta'][:,1]
    good=(150<=p)&(p<550)&(eta<2.5)&(210<=h)&(h<550)
    cell=np.column_stack([(p-150)//s,(h-210)//s,eta//.5]).astype(int)
    c=collections.defaultdict(list)
    for i in np.flatnonzero(good):c[tuple(cell[i])].append(i)
    return c,cell
def matched(w):
    grid=[]
    for size in [10,12,15,20,25,30]:
        a=[common(p,size) for p in w]
        b=[collections.Counter({k:len(g) for k,g in x.items()}) for x,_ in a]
        n=sum((b[0]&b[1]&b[2]).values())
        grid.append(dict(step_GeV=size,capacity=n))
    table(dst/'capacity.csv',grid)
    s=next(r['step_GeV'] for r in grid if r['capacity']>=2400)
    groups,cells=zip(*(common(p,s) for p in w))
    rs=np.random.default_rng(14032026)
    keys=set(groups[0]).intersection(*groups[1:])
    ids=[]
    for key in sorted(keys):
        m=min(len(x[key]) for x in groups)
        ids.extend(np.stack([rs.permutation(g[key])[:m] for g in groups],axis=1))
    ids=np.asarray(ids);ids=ids[rs.permutation(len(ids))]
    assert len(ids)>=2400
    for j in [1,2]:assert np.array_equal(cells[0][ids[:,0]],cells[j][ids[:,j]])
    table(dst/'match_indices.csv',[dict(row=i,**{k:int(v) for k,v in zip(pools,x)},**dict(zip(('jetpt','pthat','abseta'),cells[0][x[0]]))) for i,x in enumerate(ids)])
    return [R.select(a,ids[:,j]) for j,a in enumerate(w)]
def stats(w,ids,t):
    rows=[]
    for j,a in enumerate(w):
        x=a['X'][ids];q=a['meta'][ids,1]
        rows.append(dict(case=pools[j],tab=t,n=len(ids),pt=x[:,1].mean(),pt_sd=x[:,1].std(ddof=1),eta=x[:,5].mean(),
                         eta_sd=x[:,5].std(ddof=1),pthat=q.mean(),pthat_sd=q.std(ddof=1),h=R.H(x,t).mean()))
    for k in ['pt','pthat','eta']:
        for r in rows:r[k+'_smd_vs_210']=(r[k]-rows[1][k])/np.sqrt((r[k+'_sd']**2+rows[1][k+'_sd']**2)/2)
    return rows
def run():
    w=matched([R.get_signal(p) for p in pools]);b=pool('r1');a=pool('nom');a['Y1']=a['Y']
    R.setup(a);full=[];balance=[];summary=[]
    for t in [7,10]:
        ref=R.H(np.vstack([a['X'],b['X']]) if t==7 else b['X'],t).mean()
        n=2400 if t==7 else 1800
        if t==7:
            r=np.random.default_rng(20261216);r.permutation(len(b['X']))
            take=r.permutation(len(w[0]['X']))[:n]
        else:
            r=np.random.default_rng(777);r.choice(len(b['X']),10200,replace=False)
            take=r.choice(len(w[0]['X']),n,replace=False)
        balance+=stats(w,take,t)
        for j,name in enumerate(pools):
            tar=R.mixture(b,w[j],t)
            assert np.allclose(R.H(tar['X'][tar['is_replacement']],t).mean(),R.H(w[j]['X'][take],t).mean())
            rr=[]
            for i in range(20):
                y=R.evaluate(t,i,tar,ref,a['uid'])
                y.update(signal=name,up=int(y['lower']>ref))
                if name=='hard':
                    assert y['resolved']==0
                    y.update(merged=None,pool_merged=None)
                rr.append(y)
            full.extend(rr)
            s=dict(tab=t,signal=name,ref=ref,merged=rr[0]['pool_merged'],truth=rr[0]['truth'],shift=rr[0]['shift'],
                   width=np.mean([z['width'] for z in rr]),margin=np.mean([z['margin'] for z in rr]),
                   exclude=sum(z['exclude'] for z in rr),up=sum(z['up'] for z in rr))
            summary.append(s);print(s,flush=True)
            table(dst/'trials.csv',full)
    table(dst/'balance.csv',balance);table(dst/'summary.csv',summary)
if __name__=='__main__':run()
