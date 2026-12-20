"""Disentangle the pooled descriptive trend from pilot ranking and quantitative prediction."""
from lab import *
import collections
from scipy.stats import spearmanr
d=out/'07'
def r(x,y):return float(spearmanr(x,y).statistic)
def pooled():
    s=[]
    step=data('step1_autopsy_and_obs_k2')['part1b_obs_k1_vs_k2_vs_flci']
    for name,t in step.items():
        if abs(t['B']-.376)<.001:s.append(('Run2',0,name.split('_B')[0],t['rho_var_over_rg2'],t['gain_k2_vs_k1_pct']))
    hl=data('hllhc_phase2_puppi_benchmark')['by_mu']
    for m in (0,60,140,200):
        for obs,q in hl[str(m)]['R4_obs'].items():s.append(('Phase2',m,obs,q['rho_mean'],q['gain_k2_vs_k1_pct']))
    g=data('v9_geant4_closure')
    f=g['part2_anova_and_pilot']['full_anova_py8'];h=g['part3_4_blind_certification']
    for det in ['pf','calo']:
        for mu in [0,40,140,200]:
            tag=det+f'_mu{mu}'
            for obs,v in h[tag]['scenarios']['r4'].items():
                s.append((det,mu,obs,f[tag+'_'+obs]['rho'],-v['gain_vs_k1_pct']))
    assert len(s)==75
    rows=[dict(group=k,mu=m,obs=o,rho=x,gain=y,asymptotic=100*(1-1/np.sqrt(1+x))) for k,m,o,x,y in s]
    table(d/'Figure2_points.csv',rows)
    return rows
def stats(rows,kind,name):
    x=np.array([r['rho'] for r in rows]);y=np.array([r['gain'] for r in rows])
    a=100*(1.-1./np.sqrt(1.+x))
    return dict(dataset=kind,group=name,n=len(x),rho_rank=r(x,y),n_gain=int(np.sum(y>0)),
          observed_mean=np.mean(y),asymptotic_mean=np.mean(a),raw_mae=np.mean(abs(a-y)),min_gain=y.min(),max_gain=y.max())
def subgroup(rows,name,res):
    res.append(stats(rows,name,'all'))
    for k in sorted(set(x['group'] for x in rows)):
        a=[x for x in rows if x['group']==k]
        if len(a)>=4:res.append(stats(a,name,'detector_'+k))
    for obs in sorted(set(x['obs'] for x in rows)):
        a=[x for x in rows if x['obs']==obs]
        if len(a)>=4:res.append(stats(a,name,'query_'+obs))
    means=[x for x in rows if x['obs'].startswith('mean')]
    if len(means)>=4:res.append(stats(means,name,'means'))
    remain=[x for x in rows if not x['obs'].startswith('mean')]
    if len(remain)>=4:res.append(stats(remain,name,'non_means'))
def prediction(rows,reg):
    # Descriptive leave-one-query-out exercise. Reused event pools preclude out-of-study validation.
    pred=[]
    for o in sorted(set(x['obs'] for x in rows)):
        tr=[x for x in rows if x['obs']!=o]
        te=[x for x in rows if x['obs']==o]
        transform=lambda z:100*(1.-1./np.sqrt(1.+z))
        y=np.array([r['gain'] for r in tr]);x=np.array([transform(r['rho']) for r in tr])
        intercept,slope=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
        for row in te:
            p=intercept+slope*transform(row['rho'])
            pred.append(dict(reg=reg,**row,estimated=p,flat=y.mean(),abs_error=abs(p-row['gain']),flat_error=abs(y.mean()-row['gain'])))
    return pred
def main():
    allstats=[];pr=[]
    subgroup(pooled(),'Figure2',allstats)
    rows=read(d/'rank40.csv')
    for reg in ['r1','r3','r4']:
        rr=[dict(group=x['det'],mu=int(x['mu']),obs=x['obs'],rho=float(x['pilot_now']),gain=float(x[reg+'_replay'])) for x in rows]
        subgroup(rr,'pilot40_'+reg,allstats)
        pr+=prediction(rr,reg)
    cells=read(d/'S19_threeway.csv')
    lut={(x['dataset'],x['obs'],x['reg'],x['method']):x for x in cells}
    for reg in ['r1','r3','r4_est','r4_excl']:
        for metric in ['w_mean','release_w_mean']:
            a=[]
            for x in rows:
                k=x['det']+'_mu'+x['mu'];o=x['obs']
                if (k,o,reg,'k1_24k') not in lut:continue
                change=100*(1-float(lut[k,o,reg,'full_12k'][metric])/float(lut[k,o,reg,'k1_24k'][metric]))
                a.append(dict(group=x['det'],mu=int(x['mu']),obs=o,rho=float(x['pilot_now']),gain=change))
            assert len(a)==24
            subgroup(a,'S19_'+metric+'_'+reg,allstats)
    table(d/'ranks_disaggregated.csv',allstats);table(d/'leave_one_query_out.csv',pr)
    for v in allstats:
        if v['group']=='all':print(v['dataset'],round(v['rho_rank'],3),v['n_gain'],round(v['raw_mae'],2))
    for reg in ('r1','r3','r4'):
        p=[a for a in pr if a['reg']==reg]
        print('cross-query',reg,np.mean([x['abs_error'] for x in p]),np.mean([x['flat_error'] for x in p]))
if __name__=='__main__':main()
