"""Use existing records for bias, precision and response-uncertainty checks."""
import os,sys,csv,math,statistics as st
from pathlib import Path
from itertools import groupby
D=Path(__file__).resolve().parent/'scope'
D.mkdir(exist_ok=True)
repo=Path(os.environ['LS_SHIP'])
ev=repo/'verification/evidence'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def write(name,rows):
    with (D/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def near(a,b):assert abs(float(a)-float(b))<1.e-8
rows=read(ev/'08/attempt_trials.csv')
def summary(r,k):
    truth=float(r['truth']);lo=float(r['lo'+k]);hi=float(r['hi'+k]);near(hi-lo,r['w'+k])
    assert int(lo<=truth<=hi)==int(r['hit'+k])
    return hi-lo,(hi+lo)/2-truth
out=[]
for c,t in sorted({(r['cut'],r['scenario']) for r in rows}):
    v=[r for r in rows if (r['cut'],r['scenario'])==(c,t)]
    assert len(v)==len({r['trial'] for r in v})==20
    z={}
    for k in ['1','2']:
        width,errors=zip(*(summary(r,k) for r in v))
        arm='single' if k=='1' else 'paired'
        z[arm]=st.mean(width);z[arm+'_bias']=st.mean(errors);z[arm+'_sd']=st.stdev(errors)
        z[arm+'_rmse']=math.sqrt(st.mean(x*x for x in errors))
        a,=[a for a in read(repo/'revision/expected/mass_centers.csv') if a['protocol']=='attempts' and a['case']==c+' '+t and a['arm']==arm]
        for col,key in [('width',''),('midpoint_error','_bias'),('sd_error','_sd'),('rmse','_rmse')]:
            near(z[arm+key],a[col])
    z.update(pct_width_gain=100*(1-z['paired']/z['single']),pct_midpoint_rmse_gain=100*(1-z['paired_rmse']/z['single_rmse']),
             midpoint_closer=sum(abs(summary(r,'2')[1])<abs(summary(r,'1')[1]) for r in v),
             paired_narrower=sum(summary(r,'2')[0]<summary(r,'1')[0] for r in v))
    out.append(dict(cut=c,setting=t,n=20,**z))
write('mass_and_midpoint.csv',out)
aligned=read(ev/'01/matched_trials.csv')
r5=[]
for case in ('R5_Real_Herwig7_JES25','R5_strict_P0_to_P_CRN'):
    arms={}
    for a in ('k1','k2','flci_split'):
        arms[a]=sorted([r for r in aligned if r['case']==case and r['method']==a],key=lambda r:int(r['trial']))
        assert len(arms[a])==20
    for trip in zip(*arms.values()):
        for k in ('trial','truth','sim_order','observed_order','q_tr','q_ce'):
            assert len({r[k] for r in trip})==1
    for b in ('k1','flci_split'):
        p,q=arms['k2'],arms[b]
        widths=lambda rows:[float(r['hi'])-float(r['lo']) for r in rows]
        a,e=widths(p),widths(q)
        changes=[y-x for x,y in zip(a,e)]
        r5.append(dict(case=case,comparison=b,n=len(p),paired=st.mean(a),baseline=st.mean(e),
            reduction_pct=100*(1-st.mean(a)/st.mean(e)),wins=sum(x>0 for x in changes),
            mean_gain_GeV=st.mean(changes),gain_min=min(changes),gain_max=max(changes)))
write('aligned_R5.csv',r5)
g4=repo/'results/r5_audit'
sens=[]
for v in ('pf','calo'):
    for mu in ('140','200'):
        guard={x['k']:x for x in read(g4/'guard_summary.csv') if x['cell']==v+'_mu'+mu and x['obs']=='mean_mSD'}
        temp,=[x for x in read(g4/'template_summary.csv') if x['view']==v and x['mu']==mu and x['obs']=='mean_mSD' and x['alpha']=='0.05']
        a,b=[float(guard[k]['w_mean']) for k in ['k1_24k','full_12k']]
        sens.append(dict(view=v,mu=mu,wide_single=a,wide_paired=b,wide_gain_pct=100*(1-b/a),wide_constant_single=guard['k1_24k']['fallback_count'],
            wide_constant_paired=guard['full_12k']['fallback_count'],template_single=temp['single'],template_paired=temp['paired'],
            template_gain_pct=temp['gain_pct'],template_wins=temp['wins']))
write('detector_response.csv',sens)
print('Endpoints and center errors reproduced in all five settings.')
for r in r5:print(r['case'],r['comparison'],round(r['reduction_pct'],3),r['wins'])
