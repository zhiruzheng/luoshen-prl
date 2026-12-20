"""Compare historical pre-transport observables at their written precision.
HepMC hashes in these results apply only to the newly generated files.
"""
from stage_b_evidence import *
import itertools
def verify():
    fold=dest/'truth_replay'
    t0=read(dest/'shards.csv')
    check={(int(r['batch']),int(r['shard'])):r for r in t0}
    cols=None;agg=collections.defaultdict(list)
    duplicate=0;heps=set();counts={};diffs=[];tags=[]
    for name,z,m in archive():
        if not name.startswith('stage_b/') or not name.endswith('.tsv'):continue
        lab=Path(name).parts[1];k=next(k for k,s in sets.items() if s[0]==lab)
        j=int(Path(name).stem.split('_')[-1])
        rec=check[k,j]
        if k==2:continue
        mark=fold/f'b{k}_{j:03d}.json'
        cap=fold/f'b{k}_{j:03d}.tsv.gz'
        a=load(mark)
        assert a['hash']==sha(cap) and a['fingerprint'][-1]==rec['tsv_sha']==m['sha256']
        assert int(rec['gen_seed'])==a['seed']
        with gzip.open(cap,'rt') as fd:
            fields=next(fd).rstrip().split('\t')
            values=list(csv.reader(fd,delimiter='\t'))
        hashes=[r[-1] for r in values]
        duplicate+=sum(v in heps for v in hashes)+len(hashes)-len(set(hashes));heps.update(hashes)
        cols=fields[:-1]
        hdr,matrix=z.split(b'\n',1)
        assert hdr.decode().rstrip().split('\t')[:16]==cols
        truth=np.loadtxt(io.BytesIO(matrix),usecols=range(16))
        regen=np.array([r[:-1] for r in values],dtype='f8')
        assert truth.shape==regen.shape==(int(rec['n_raw']),16) and np.all(truth[:,0]==regen[:,0])
        err=np.abs(regen-truth)
        keep=lambda x:((x[:,1]==1)&(x[:,3]>=150))
        t,r=keep(truth),keep(regen)
        exact=np.all(err==0,axis=1)
        # The following differences quantify discrepancies. None is rounded into equality.
        for i in np.flatnonzero(~exact):
            diffs.append(dict(batch=k,shard=j,event=i,old_pass=int(t[i]),replay_pass=int(r[i]),
                 **{key:regen[i,jj]-truth[i,jj] for jj,key in enumerate(cols[1:],1) if err[i,jj]>0}))
        counts[k,j]=dict(batch=k,shard=j,orig=rec['tsv_sha'],regenerated=sha(cap),seed=a['seed'],n=len(t),exact=int(exact.sum()),
             max_abs_m=float(err[:,2].max()),max_abs_pt=float(err[:,3].max()),selection_changes=int((t!=r).sum()),
             retained_orig=int(t.sum()),retained_new=int(r.sum()),new_hepmc=a['hepmc'])
        agg[k].append((truth,regen))
        assert int(t.sum())==int(rec['n_pass'])
    assert len(counts)==420
    table(dest/'regen_shards.csv',[counts[k] for k in sorted(counts)])
    if diffs:table(dest/'regen_nonidentical.csv',diffs)
    summary=[];metric=[]
    for k in sorted(agg):
        t,r=[np.concatenate(x) for x in zip(*agg[k])]
        diff=np.abs(t-r);same=np.all(diff==0,axis=1)
        summary.append(dict(batch=k,n=len(t),exact=int(same.sum()),same_fraction=same.mean(),retained=int(keep(t).sum()),
            fiducial_changes=int((keep(t)!=keep(r)).sum()),n_mass_diff_gt0p01=int((diff[:,2]>.01).sum()),n_mass_diff_gt1=int((diff[:,2]>1).sum()),
            n_mass_diff_gt10=int((diff[:,2]>10).sum()),n_tau21_diff_gt0p01=int((diff[:,4]>.01).sum())))
        for i,key in enumerate(cols[1:],1):
            x=diff[:,i]
            metric.append(dict(batch=k,key=key,nonzero=np.count_nonzero(x),abs_mean=x.mean(),q99=np.quantile(x,.99),q999=np.quantile(x,.999),maximum=x.max()))
    table(dest/'regen_summary.csv',summary);table(dest/'regen_fields.csv',metric)
    assert sum(x['n'] for x in summary)==52000
    emit(dest/'regen_identity.json',dict(total=52000,unique_new_event_hashes=len(heps),duplicated_new_serializations=duplicate,
         n_exact=sum(x['exact'] for x in summary),n_changed_selection=sum(x['fiducial_changes'] for x in summary),original_per_event_hepmc_hashes=False,not_regenerated_hw7=10000))
    print(load(dest/'regen_identity.json'));print(summary)
if __name__=='__main__':verify()
