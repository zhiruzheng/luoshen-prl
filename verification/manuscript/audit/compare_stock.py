"""Compare fresh Geant4 stock calls to original raw events. No pooling across test conditions."""
from lab import *
from stage_b_evidence import archive,sets
import io,re,collections
dest=out/'06'/'native'
def tally(label,old,new):
    a,b=old.splitlines(),new.splitlines()
    hdr=a[0].decode().split()
    newhdr=b[0].decode().split()
    extra={f'{d}{u}_j_{f}' for d in 'cp' for u in (40,140,200)
           for f in ('has','m','pt','tau21','msd','nconst','abseta')} if label=='original_hard_regenerated_pileup' else set()
    assert len(newhdr)==len(set(newhdr)) and len(hdr)==len(set(hdr))
    assert set(newhdr)==set(hdr)|extra and not (extra&set(hdr)) and len(a)>=len(b)
    x=np.loadtxt(a[1:len(b)]);y=np.loadtxt(b[1:])[:,[newhdr.index(s) for s in hdr]]
    ci={k:j for j,k in enumerate(hdr)}
    assert np.array_equal(x[:,0],y[:,0])
    tag=['g']+[k[:-4] for k in hdr if k.endswith('_has') and k!='g_has']
    rows=[]
    for i in range(len(x)):
        for t in tag:
            ks=[ci[t+'_'+q] for q in ('has','m','pt','tau21','msd','nconst','abseta')]
            tab=np.abs(x[i,ks]-y[i,ks])
            record=dict(test=label,row=i,channel=t,truth_same=int(np.all(x[i,1:16]==y[i,1:16])),equal_fields=int(np.sum(tab==0)),exact=int(np.all(tab==0)),
                      old_m=x[i,ks[1]],new_m=y[i,ks[1]],old_sd=x[i,ks[4]],new_sd=y[i,ks[4]],
                      **{t:float(r) for t,r in zip(('has','m','pt','tau21','msd','nconst','abseta'),tab)})
            rows.append(record)
    return rows
def run():
    oldG=old/'geant4_fullsim';sub=dest/'replay';rows=[]
    for nm in ['0.5','1.0','2.0']:
        rows+=tally('original_hepmc_'+nm,(oldG/f'cut_audit_shards/cut_{nm}_s0.tsv').read_bytes(),(sub/f'matched_cut_{nm}.tsv').read_bytes())
    rows+=tally('original_hard_regenerated_pileup',(oldG/'smoke_pair_pu5.tsv').read_bytes(),(sub/'stock.tsv').read_bytes())
    seen=[]
    for name,data,m in archive():
        if not (name.startswith('stage_b/') and name.endswith('.tsv')):continue
        k=next(v for v,x in sets.items() if x[0]==Path(name).parts[1])
        i=int(Path(name).stem.split('_')[-1])
        for new in sub.glob(f'b{k}_{i:03d}_*.tsv'):
            rows+=tally(new.stem,data,new.read_bytes());seen.append(new.stem)
    assert len(seen)==7
    table(dest/'stock_event_pairs.csv',rows)
    summary=collections.defaultdict(list)
    for r in rows:
        tag=r['test']
        if tag.startswith('b'):tag='regenerated_hard_original_pileup_'+tag.split('_')[-1]
        k=r['channel']
        kind='truth' if k=='g' else ('zero_' if k[1]=='0' else 'overlay_')+k[0]
        if k.endswith('_j'):kind+='_shift'
        summary[tag,kind].append(r)
    res=[]
    for (tag,k),values in summary.items():
        m=np.array([q['m'] for q in values]);s=np.array([q['msd'] for q in values])
        res.append(dict(test=tag,group=k,views=len(m),exact_rows=sum(z['exact'] for z in values),
            exact_fields=sum(z['equal_fields'] for z in values),n_fields=7*len(m),median_abs_mass=np.median(m),maximum_abs_mass=m.max(),
            median_abs_groomed=np.median(s),maximum_abs_groomed=s.max(),all_truth_fields_equal=sum(z['truth_same'] for z in values),
            fraction_within_001_GeV=np.mean(m<=.01)))
    table(dest/'stock_summary.csv',res)
    for r in res:
        if r['group'] in ('truth','zero_p','overlay_p'):print(r['test'],r['group'],r['exact_rows'],r['views'],r['median_abs_mass'])
if __name__=='__main__':run()
