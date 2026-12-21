"""Additional conditional, matched-cost PF checks in disjoint groups."""
import sys,math,os
from pathlib import Path
from transport_folds import sample
from transport_widths import estimate,load_channel,stack,tier,L,table,read,digest,sha,emit
from threadpoolctl import threadpool_limits
import numpy as np
D=Path(__file__).resolve().parent
path=tier(8)
costs=read(Path(os.environ['LS_SHIP'])/'revision/expected/costs.csv')
f,a=[next(t for t in costs if t['method']==k) for k in ['full','pu12']]
target=int(12000*float(f['marginal_h'])/float(a['marginal_h']))
assert target==23224 and target//8==2903
def run():
    sets=load_channel(8)
    check=read(path/'small_folds.csv')
    rows=[]
    methods=['k1_24k','full_12k','pu_12k','pu_eqtot']
    def make(d,n,seed):
        x,y,u=stack(d,n);q=d['data'];p=len(x)//2
        rng=np.random.default_rng(seed)
        idx=np.r_[rng.permutation(p),p+rng.permutation(p)]
        obs=rng.permutation(len(q['X']))
        return x[idx],y[:,:,idx,:],q['Y'][:,0,obs],digest(u[idx]),digest(q['uid'][obs])
    for i in range(8):
        seed=589001+i
        x,y,data,s,t=make(sample(sets,i),1,seed)
        for m in range(3):
            r=estimate(x,y[m],data[m],sel=methods,obslist=['mean_mSD'])
            d={k['method']:k for k in r};e=d['pu_eqtot']
            assert e['n']==2903
            h,=[r for r in check if r['channel']=='PF' and int(r['model'])==m and int(r['group'])==i]
            for key,arm in zip(['single','full','overlay'],methods[:3]):
                assert abs(float(h[key])-d[arm]['width'])<1e-8
            row=dict(group=i,model=m,seed=seed,nominal=s,data=t,**{key:d[key]['width'] for key in methods},
                lo=e['lo'],hi=e['hi'],gain_GeV=d['full_12k']['width']-e['width'],matched_hard=e['n'])
            rows.append(row)
    table(path/'cost_folds.csv',rows)
    report=[]
    for m in range(3):
        for label,start in [('all',0),('remaining',1)]:
            u=[r for r in rows if r['group']>=start and r['model']==m]
            delta=np.array([x['gain_GeV'] for x in u]);avg={k:np.mean([x[k] for x in u]) for k in methods}
            report.append(dict(model=m,scope=label,n=len(u),**avg,gain_GeV=delta.mean(),gain_pct=100*delta.mean()/avg['full_12k'],
                wins=sum(delta>0),gain_se=delta.std(ddof=1)/np.sqrt(len(delta)),smallest=delta.min(),largest=delta.max()))
    table(path/'cost_group_summary.csv',report)
    original=L.cost_budget
    orig=original(200)
    fixed=[];archive=read(path/'widths.csv')
    for i in range(20):
        seed=4200200+173*i
        x,y,data,s,t=make(sets,8,seed)
        for m in range(4):
            old,=[r for r in archive if r['model']==r['target']==str(m) and r['trial']==str(i) and r['obs']=='mean_mSD' and r['method']=='pu_eqtot']
            try:
                L.cost_budget=lambda mu:(orig[0],target)
                new,=estimate(x,y[m],data[m],sel=['pu_eqtot'],obslist=['mean_mSD'])
            finally:L.cost_budget=original
            assert new['n']==target
            fixed.append(dict(model=m,trial=i,old_n=old['n'],old_width=old['width'],nominal=s,data=t,**new))
    table(path/'corrected_widths.csv',fixed)
    z=[]
    for m in range(4):
        est=[r for r in fixed if r['model']==m]
        bf=[float(r['width']) for r in archive if r['model']==r['target']==str(m) and r['obs']=='mean_mSD' and r['method']=='full_12k']
        a=np.array([r['width'] for r in est]);b=np.array(bf)
        assert len(a)==len(b)==20 and all(0<=r['lo']<r['hi']<=160 for r in est)
        z.append(dict(model=m,n=target,mean=a.mean(),full=b.mean(),old=np.mean([float(r['old_width']) for r in est]),
            paired_delta_GeV=np.mean(b-a),gain_pct=100*(1-a.mean()/b.mean()),wins=sum(a<b)))
    table(path/'corrected_cost_summary.csv',z)
    print(report[1],z,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()
