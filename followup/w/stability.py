"""Paired, within-partition stability under the historical tracker. No occupancy simulation."""
import os,csv,gzip,hashlib,sys,math,statistics
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parent
repo=Path(os.environ.get('LS_SHIP',home.parents[1]))
archive=repo/'verification/evidence/07'
out=home/'results'
def sh(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()
def main():
    with gzip.open(archive/'S19_history_intervals.csv.gz','rt') as fp:
        base={(int(r['trial']),r['method']):r for r in csv.DictReader(fp) if r['mu']=='200' and r['reg']=='r1' and r['obs']=='mean_mSD' and r['det']=='pf'}
    with (out/'baseline_resamples.csv').open() as fp: rows=list(csv.DictReader(fp))
    assert len(rows)==600
    orig={};res=[];tests=[]
    for j,row in enumerate(rows):
        i,k=divmod(j,6)
        assert (i,k)==(int(row['partition']),int(row['replicate']))
        if k==0:
            seed=420000+173*i
            gen=np.random.default_rng(seed)
            mc=gen.permutation(24497)[:24000];q=gen.choice(8329,6000,replace=False)
            a,b=mc,q
        else:
            seed=77100000+100*i+k
            gen=np.random.default_rng(seed)
            def sample(ids,group):
                return np.concatenate([gen.choice(ids[l:h],h-l,replace=True) for l,h in zip(group,group[1:])])
            a=sample(mc,[0,3000,6000,12000,24000])
            b=sample(q,[0,1500,6000])
        assert seed==int(row['seed']) and sh(a+2000)==row['mc_hash'] and sh(b)==row['obs_hash']
        for n in [12000,24000]:assert not np.intersect1d(a[:n//4],a[n//4:n]).size
        assert not np.intersect1d(b[:1500],b[1500:]).size
        vals=[]
        for label,arm in [('single','k1_24k'),('full','full_12k'),('overlay','pu_12k')]:
            lo,hi=[float(row[label+'_'+s]) for s in ['lo','hi']]
            assert lo<=hi and abs(float(row[label])-(hi-lo))<1e-9
            if k==0:
                for z,coord in [(lo,'lo'),(hi,'hi')]:assert abs(z-float(base[i,arm][coord]))<1e-7
            vals.append(hi-lo)
        if k==0:orig[i]=vals
        else:res.append(vals)
    for name,entries in [('original_partitions',list(orig.values())),('within_role_cluster_refits',res)]:
        x=np.asarray(entries);a,b,c=x.T
        y=a-c;d=a-b
        assert np.all(d>0)
        pooled=y.mean()/d.mean()
        r=y/d
        z=dict(design=name,n=len(a),single=a.mean(),full=b.mean(),overlay=c.mean(),
               ratio_of_mean_gains=pooled,ratio_025=np.quantile(r,.025),ratio_median=np.median(r),ratio_975=np.quantile(r,.975),
               n_overlay_narrower_than_single=int(sum(c<a)),n_overlay_narrower_than_full=int(sum(c<b)),
               min_full_gain=d.min(),split_mcse=((y-pooled*d).std(ddof=1)/d.mean()/math.sqrt(len(y))) if name=='original_partitions' else '')
        for k in ['single','full','overlay']:
            for pct in [.025,.975]:z[k+'_'+str(pct)]=np.quantile(x[:,['single','full','overlay'].index(k)],pct)
        tests.append(z)
        print(name,'widths',x.mean(0).round(5),'pooled retention',round(pooled,6),'descriptive range',np.quantile(r,[.025,.975]).round(5))
    f=out/'baseline_summary.csv'
    if '--write' in sys.argv:
        with f.open('w',newline='') as fp:
            w=csv.DictWriter(fp,list(tests[0]),lineterminator='\n')
            w.writeheader();w.writerows(tests)
    else:
        with f.open() as fp: prev=list(csv.DictReader(fp))
        assert len(prev)==len(tests)
        for x,y in zip(tests,prev):
            for k in x:
                if str(x[k])!=y[k]:assert abs(float(x[k])-float(y[k]))<1e-8
if __name__=='__main__':main()
