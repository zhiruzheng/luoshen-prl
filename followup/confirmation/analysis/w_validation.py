"""Leave out a technically interrupted block and check all outputs twice, without changing primary cohort."""
from pathlib import Path
import confirm as study
import hashlib,csv,math,sys,os,json
import numpy as np
from scipy.stats import binomtest
from audit import read
base=study.home
orig=base/'w'
copy=base/'private'/'second_W'
study.out=copy
study.main()
for name in ('rows','sides','summary','comparisons','shards'):
    a=(orig/(name+'.csv')).read_bytes()
    assert a==(copy/(name+'.csv')).read_bytes()
    print('matches',name,hashlib.sha256(a).hexdigest())
trials=read(orig/'rows.csv')
z={(int(r['trial']),r['method']):r for r in trials if r['hypothesis']=='injected'}
records=[]
for drop in [None,*range(100,132)]:
    I=[i for i in range(100,132) if i!=drop]
    a,b,c=[sum(int(z[i,m]['excluded']) for i in I) for m in ('k1','k2','split_flci')]
    x=[int(z[i,'k2']['excluded'])-int(z[i,'k1']['excluded']) for i in I]
    win=x.count(1);lose=x.count(-1)
    p=binomtest(win,win+lose).pvalue if win+lose else 1.
    records.append(dict(excluded_block=drop if drop is not None else 'none',n=len(I),single=a,paired=b,split_flci=c,paired_only=win,single_only=lose,mc_p=p))
study.w.put(orig/'leave_out.csv',records)
print('technical sensitivity:',records[24])
print('range:',min(q['mc_p'] for q in records[1:]),max(q['mc_p'] for q in records[1:]))
# Independently reconstruct the S7 query directly on generated truth and the disjoint reference IDs.
ids=[]
old=study.w.rows(study.repo/'verification/evidence/03/blocks/shards.csv')
known={int(q['gen']) for q in old}
known.update({int(r['gen_seed']) for r in read(study.repo/'followup/w/results/shards.csv')})
assert not known.intersection({int(x.split()[3]) for x in study.lines})
for i in range(100,132):
    def population(kind):
        y=[]
        for s in study.lines:
            name=s.split()[0]
            if name.startswith(f'c{i}_{kind}_'):
                with np.load(study.root/(name+'.npz'),allow_pickle=False) as a:
                    ok=a['has'][:,0]&a['has'][:,1]
                    x=a['X'][ok].astype('f8')
                    mass=x[:,3];tau=x[:,2]
                    y.extend(np.exp(-.5*((mass-76.)/14)**2)/(1+np.exp((tau-.55)/.08)))
        return y
    for h,mean in [('null',np.mean(population('null')[:12000])),('injected',np.mean(population('back')[:10200]+population('sig')[:1800]))]:
        r=[x for x in trials if int(x['trial'])==i and x['hypothesis']==h]
        assert len(r)==3
        for row in r:assert abs(mean-float(row['truth']))<1.e-11
        ids.append(dict(i=i,h=h,truth=mean,ref=float(r[0]['ref']),shift=mean-float(r[0]['ref'])))
study.w.put(orig/'signal.csv',ids)
print('Mean truth signal shift',np.mean([s['shift'] for s in ids if s['h']=='injected']))
