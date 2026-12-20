"""Truth filtering of regenerated Delphes cohorts, before any downstream folds."""
from new_data import *
from collections import defaultdict
from itertools import chain
def tally(plan):
    groups=defaultdict(list)
    rows=[]
    for line in plan:
        name,mode,n,g,d,p,win,d2,kind=line.split()
        block,threshold,cohort,i=name.split('_')
        meta=load(fresh/kind/(name+'.json'))
        f=fresh/kind/(name+'.npz')
        assert meta['command']==line and meta['features']==sha(f)
        with np.load(f,allow_pickle=False) as z:
            tr,det=z['has'][:,:2].T
            paired='has2' in z
            sec=z['has2'] if paired else np.ones_like(det,dtype=bool)
            m=np.clip(z['X'][:,0].astype(float),0,160)
            assert tr.dtype==bool and len(tr)==int(n) and len(det)==len(sec)==len(m)
            good=tr&det&sec
            assert good.sum()==meta['kept'] and paired==(cohort=='sim')
            if (~det).any():assert (z['Y'][~det]==0).all()
            if paired and (~sec).any():assert (z['Y2'][~sec]==0).all()
            def summarize(mask):
                return int(mask.sum()),float(m[mask].sum())
            counts={'raw':len(tr),'truth_present':int(tr.sum()),'first_present':int(det.sum()),
                'truth_missing_detector_present':int((~tr&det).sum()),'both_missing':int((~tr&~det).sum()),
                'truth_without_first':int((tr&~det).sum()),'first_matches':int((tr&det).sum()),
                'lost_only_second':int((tr&det&~sec).sum()),'kept':int(good.sum()),
                'sum_m_truth':summarize(tr)[1],'sum_m_first_matches':summarize(tr&det)[1],'sum_m_both':summarize(good)[1]}
            rows.append(dict(shard=name,paired=int(paired),seed=g,**counts))
            groups[threshold,cohort].append(counts)
    outrows=[]
    for (threshold,cohort),rg in sorted(groups.items()):
        a={k:sum(r[k] for r in rg) for k in rg[0]}
        for tag,den in [('truth','truth_present'),('first_matches','first_matches'),('both','kept')]:
            a['mean_m_'+tag]=a['sum_m_'+tag]/a[den]
        a.update(mass_change_GeV=a['mean_m_both']-a['mean_m_truth'],presence_filter_pct=100*(1-a['kept']/a['truth_present']))
        outrows.append(dict(threshold=threshold,cohort=cohort,shards=len(rg),**a))
    assert len(outrows)==9 and len(rows)==840
    assert sum(a['raw']*(1+(a['cohort']=='sim')) for a in outrows)==4112000
    table(out/'06'/'acceptance_by_shard.csv',rows)
    table(out/'06'/'acceptance.csv',outrows)
    print('acceptance',[(x['threshold'],x['cohort'],x['raw'],x['truth_without_first'],x['lost_only_second'],x['kept']) for x in outrows])
if __name__=='__main__':
    tally(chain.from_iterable((out/'plans'/f).read_text().strip().splitlines() for f in ['independent.jobs','r2.jobs']))
