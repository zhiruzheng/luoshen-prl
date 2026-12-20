"""Independent arithmetic from the sixty recovered B3 files. No new fits here."""
from lab import *
import gzip,collections
d=out/'07'
def key(z):return z['det'],int(z['mu']),z['obs'],z['reg'],z['method']
def originals():
    chunks=collections.defaultdict(dict);series=collections.defaultdict(dict)
    for z in read(d/'production_chunks.csv'):
        v=key(z);i=int(z['start'])
        assert i not in chunks[v] and int(z['n'])==10
        chunks[v][i]=z
    with gzip.open(d/'production_trials.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            v=key(r);i=int(r['trial'])
            assert i not in series[v]
            series[v][i]=float(r['width'])
    assert len(chunks)==len(series)==1056 and set(chunks)==set(series)
    return chunks,series
def summary():
    chunks,series=originals()
    w={v:np.array([s[i] for i in range(100)]) for v,s in series.items()}
    full=data('v10_selective_resimulation')['block3_phase3_4_100tr_budget']
    check=[]
    for v,y in w.items():
        det,mu,obs,reg,arm=v
        arc=full[f'{det}_mu{mu}']['by_obs'][obs][reg][arm]
        assert set(chunks[v])==set(range(0,100,10))
        for i,c in chunks[v].items():assert abs(y[i:i+10].sum()-float(c['sum_width']))<1e-9
        a=w[(*v[:-1],'k1_24k')];b=w[(*v[:-1],'full_12k')];f=w[(*v[:-1],'flci_24k')]
        sums={z:sum(int(c[q]) for c in chunks[v].values()) for z,q in [('cov','hit'),('excl_1s','exclude1'),('excl_2s','exclude2')]}
        nums=dict(w_mean=y.mean(),w_sd=y.std(ddof=1),vs_k1_pct=100*(y.mean()-a.mean())/a.mean(),
                  vs_flci_pct=100*(y.mean()-f.mean())/f.mean(),**sums)
        if arm.startswith('pu_'):
            denom=a.mean()-b.mean()
            nums['eta_cert_vs_k1_pct']=100*(a.mean()-y.mean())/denom if abs(denom)>1e-9 else 0.
        worst=max(abs(x-arc[k]) for k,x in nums.items())
        assert np.all(y>0) and worst<1e-9 and int((y<b).sum())==arc['paired_vs_full']['wins_a_lt_b']
        check.append(dict(det=det,mu=mu,obs=obs,reg=reg,method=arm,**nums,max_delta=worst,wins_full=int((y<b).sum()),wins_single=int((y<a).sum())))
    table(d/'S19_production_reaggregated.csv',check)
    z={'shards':len(set(c['sha'] for z in chunks.values() for c in z.values())),'trial_widths':sum(len(x) for x in w.values()),'cells':len(check),
        'max_numeric_error':max(x['max_delta'] for x in check),'old_per_trial_endpoints':False}
    emit(d/'S19_production_summary.json',z);print(z)
def verify_fitted():
    chunks,series=originals();diff=collections.defaultdict(list)
    counts=collections.defaultdict(lambda:np.zeros(3,dtype=int))
    seen=set();e=0
    with gzip.open(d/'S19_history_intervals.csv.gz','rt') as f:
        for z in csv.DictReader(f):
            v=key(z);i=int(z['trial']);start=i//10*10
            assert (v,i) not in seen;seen.add((v,i))
            low,high,truth,py=map(float,[z[k] for k in ['lo','hi','truth','py8']])
            assert np.isfinite([low,high,truth,py]).all() and low<=high
            diff[v].append(abs((high-low)-series[v][i]))
            hit=low<=truth<=high;ex1=ex2=False
            if z['reg']=='r4_excl':
                ex1=float(z['lo_one_sided'])>py
                ex2=low>py or high<py
            counts[v,start]+=np.array([hit,ex1,ex2],dtype=int)
    assert len(seen)==105600
    result=[]
    for (v,start),obs in counts.items():
        raw=chunks[v][start]
        error=obs-np.array([int(raw[k]) for k in ['hit','exclude1','exclude2']])
        result.append(dict(det=v[0],mu=v[1],obs=v[2],reg=v[3],method=v[4],start=start,shard=raw['shard'],hit_change=error[0],one_change=error[1],two_change=error[2],cell_max_width_diff=max(diff[v])))
    assert len(result)==10560
    table(d/'S19_chunk_checks.csv',result)
    err=np.array([x for a in diff.values() for x in a])
    z=dict(rows=len(seen),chunks=len(result),n_delta_gt_1e_7=int((err>1.e-7).sum()),max_delta=err.max(),median_delta=np.median(err),
           changed={k:sum(r[k]!=0 for r in result) for k in ['hit_change','one_change','two_change']})
    emit(d/'S19_chunk_summary.json',z);print(z)
def compare_22():
    # Verify the pre-existing numerical event replay, including the sign checks.
    arc=release/'results/independent_qcd_ref/trials.csv'
    new=base/'replay22/trials.csv'
    idx=('det','mu','obs','reg','trial','method')
    def loadrow(r):
        return tuple(r[k] for k in idx),{k:float(x) for k,x in r.items() if k not in idx}
    with arc.open() as f:a=dict(loadrow(r) for r in csv.DictReader(f))
    assert len(a)==60000
    agg=collections.defaultdict(list)
    with new.open() as f:
        for r in csv.DictReader(f):
            k,y=loadrow(r)
            assert a.pop(k)==y and all(np.isfinite(list(y.values())))
            assert y['lo_2s']<=y['hi_2s']
            assert int(y['lo_2s']<=y['true_delta']<=y['hi_2s'])==y['cov_2s']
            assert int(y['margin_1s']>0)==y['excl_1s']
            assert int(y['lo_2s']>0 or y['hi_2s']<0)==y['excl_2s']
            agg[(*k[:4],k[5])].append(y)
    assert not a
    table(d/'S22_cells.csv',[dict(det=k[0],mu=k[1],obs=k[2],reg=k[3],method=k[4],n=len(rr),mean_width=np.mean([z['width_2s'] for z in rr]),
         **{f:sum(int(r[f]) for r in rr) for f in ('cov_2s','excl_1s','excl_2s','empty')}) for k,rr in agg.items()])
    z=dict(n=60000,cells=len(agg),all_fields_match=True,archive=sha(arc),replay=sha(new))
    emit(d/'S22_event_check.json',z);print(z)
if __name__=='__main__':
    if 'fitted' in sys.argv:verify_fitted()
    else:summary();compare_22()
