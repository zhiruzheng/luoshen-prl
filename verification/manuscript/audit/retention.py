"""Generate the additional pre-specified retention check using tables only."""
from pathlib import Path
import argparse,math,json,csv,statistics,collections,os
clip=lambda x:max(0.,min(1.,x))
def table(p,q):
    keys=list(dict.fromkeys(k for row in q for k in row))
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(q)
def load(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def summarize(m,u,f,p):
    M,A,VS,VB,VSB=[float(m[k]) for k in ('M','A','VS','VB','VSB')]
    assert u>0 and p>0 and f>0 and abs(M-A-VS-VB-VSB)<1.e-6*max(1,M),(m,M-A-VS-VB-VSB)
    observed=(u-p)/(u-f) if u>f else None
    result=dict(M=M,A=A,VS=VS,VB=VB,VSB=VSB,single=u,full=f,overlay=p,
                full_gain=1-f/u,overlay_gain=1-p/u,obs_fraction=observed)
    for k,q in [('paired',A+VS),('pure_only',A+VS+VSB),('constant',None)]:
        if q is None:raw=.5
        elif M<=A or A<0 or q<0:raw=None
        else:raw=(math.sqrt(M)-math.sqrt(q))/(math.sqrt(M)-math.sqrt(A))
        score=.5 if raw is None else clip(raw)
        result[k+'_raw']=raw
        result[k+'_score']=score
        result[k+'_decision_error']=None if observed is None else abs(score-clip(observed))
        result[k+'_scaled_error_pp']=100*abs(u-p-score*(u-f))/u
    return result
def run(n=None,calo=False):
    path=root/'evidence'
    if n is None:
        dr=path/'07'
        pilot=json.loads((base/'original/results/real_cpp_v9_geant4_closure.json').read_bytes())['part2_anova_and_pilot']['pilot_rho_py8']
        q=load(dr/'S19_threeway.csv')
        rows=[]
        for col,name in [('history_w_mean','V10.1'),('release_w_mean','fb101e7')]:
            by=collections.defaultdict(dict)
            for r in q:
                if r['reg']=='r1':by[r['dataset'],r['obs']][r['method']]=float(r[col])
            assert len(by)==24
            for (ds,obs),v in sorted(by.items()):
                src=pilot[ds+'_'+obs]
                assert src['n_eval']==1400
                rows.append(dict(study=name,cell=ds,obs=obs,**summarize(src,v['k1_24k'],v['full_12k'],v['pu_12k'])))
    else:
        dr=path/'06/native'/f'tier_{n}';rows=[]
        if calo:dr=dr/'calo'
        q=load(dr/'summary.csv')
        for m in load(dr/'pilot_moments.csv'):
            if m['train']!=m['model'] or int(m['model'])>=4:continue
            g=m['model'];obs=m['obs']
            v={z['method']:float(z['width']) for z in q if z['model']==z['target']==g and z['obs']==obs}
            rows.append(dict(study='calo' if calo else 'new',cell=g,obs=obs,**summarize(m,v['k1_24k'],v['full_12k'],v['pu_12k'])))
        assert len(rows)==(4 if calo else 16)
    table(dr/'pilot_retention.csv',rows)
    estimates=[]
    for study in sorted(set(z['study'] for z in rows)):
        for obs in ['all','mean_mass','mean_mSD','W_2D_mSD_smooth','W_2D_smooth']:
            group=[v for v in rows if v['study']==study and obs in ['all',v['obs']]]
            assert group
            defined=[v for v in group if v['obs_fraction'] is not None]
            out=dict(study=study,obs=obs,n=len(group),positive_full=len(defined))
            for k in ('paired','pure_only','constant'):
                out[k+'_fallback']=sum(r[k+'_raw'] is None for r in group)
                out[k+'_clipped']=sum(r[k+'_raw'] is not None and not 0<=r[k+'_raw']<=1 for r in group)
                out[k+'_mean_scaled_pp']=statistics.mean(r[k+'_scaled_error_pp'] for r in group)
                out[k+'_mean_decision_pct']=100*statistics.mean(r[k+'_decision_error'] for r in defined) if defined else None
            out['interaction_better']=sum(r['paired_decision_error']<r['pure_only_decision_error'] for r in defined)
            estimates.append(out)
            if obs=='all':print(out)
    table(dr/'pilot_retention_summary.csv',estimates)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tier',type=int,choices=(1,2,4,8))
    ap.add_argument('--calo',action='store_true')
    root=Path(os.environ.get('LS_FIVE',Path(__file__).resolve().parents[2]))
    base=Path(os.environ.get('LS_BASE',root/'inputs'))
    args=ap.parse_args()
    run(args.tier,args.calo)
