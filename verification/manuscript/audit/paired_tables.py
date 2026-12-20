"""Regenerate matched S5/S6 as distinct, locked analyses with per-trial evidence."""
from lab import *
from concurrent.futures import ProcessPoolExecutor
import argparse
target=out/'01'
def init():
    global n,obs,v,e,f,cfg,offset,ref,cal,tag
    select_version('corrected')
    import run_inpac_v3_final_audit as v
    import run_inpac_strict_lb_and_external_baselines as e
    import run_inpac_final_closures as f
    import inpac_certifier_core as core
    n,obs=inputs();obs[3]=mix(obs[0],obs[3]);obs.append(obs[4])
    f.BASE=old
    cal=load(target/'locked_calibration.json');Ep=cal['exact_betting_supermartingale']
    scale,sl=f.split_calibration(n,get('nom_monash_crn_jes25'))
    offset=sl.start
    assert offset==14000 and len(n['X'][sl])>=32000
    cfg=[]
    for j,k in enumerate(cases):
        cfg.append(dict(B=.465 if j==3 else .376,alpha_pw=.05,eps1=0.,eps2=0.))
        if j==4:
            # Nominal JES row is a stipulated sensitivity, not the exception-aware guarantee.
            cfg[j].update({p:data('k2_delphes_showdown')['meta']['budgets'][k][p] for p in ('eps1','eps2')})
        if j==5:cfg[j].update(eps1=Ep['eps1_P_cert'],eps2=Ep['eps2_P_cert'],alpha_pw=.05-2*cal['delta_crn'])
    ref={k:float(np.clip(o['X'][:,0],0,160).mean()) for k,o in zip(cases,obs)}
    payload=dict(X_nom=n['X'][sl],Y1_nom=n['Y1'][sl],Y2_nom=n['Y2'][sl],sd_y=scale,
        truth_meanM=ref,Y_obs_pools={k:o['Y'] for k,o in zip(cases,obs)})
    v._G.update(payload);e._G.update(payload)
    f._G.update(payload,Y_obs_pool=obs[-1]['Y'],X_obs_pool=obs[-1]['X'],exception_hi=cal['exception_hi'])
    tag=hashlib.sha256((''.join(sha(k.__file__) for k in [v,e,f,core])+sha(__file__)+json.dumps([ref,cfg,cal])).encode()).hexdigest()
def job(jt):
    j,t=jt;c=cases[j];k=cfg[j]
    fl=target/'locked_trials'/f'{j}_{t:02d}.json'
    if fl.is_file():
        saved=load(fl)
        if saved['signature']!=tag:raise ValueError('protocol changed')
        return saved['entries']
    if j==5:
        p,s=observe(f._run_r5_trial,((t,k['B'],k['eps1'],k['eps2'],k['alpha_pw']),),['idx32','idxQ'])
    else:p,s=observe(v._run_paired_width_trial,((c,t,k),),['idx32','idxQ'])
    a,b=observe(e._run_ext_trial,((c,t,k),),['idx32','idxQ','br1','pt_split','pt_nosplit','se_split','se_nosplit','bmax_split','bmax_nosplit'])
    assert all(np.array_equal(s[u],b[u]) for u in ('idx32','idxQ'))
    sim=s['idx32']+offset;observed=obs[j]['uid'][s['idxQ']]
    assert len(np.unique(sim))==32000 and sim.min()>=offset and len(np.unique(observed))==12000
    common=dict(case=c,trial=t,seed=30000+173*t+sum(map(ord,c))%997,truth=ref[c],**k,
      sim_order=digest(sim),observed_order=digest(observed),**folds(sim,observed))
    entries=[]
    for m in ['k1','k2','flci_split','flci_nosplit','obu_coarse']:
        z=p if m.startswith('k') else a
        lo,hi=z['lo_'+m],z['hi_'+m]
        assert abs(z['w_'+m]-(hi-lo))<1e-8
        raw_pad=0.
        if m.startswith('flci_') and j==5:
            # FLCI receives the same bound on exceptional mass, evaluated for its own bridge.
            raw_pad=cal['exception_hi']*(b['br1']['g_range'][1]-b['br1']['g_range'][0])*160
            name=m[5:];se=b['se_'+name]
            hw=e.armstrong_kolesar_cv((b['bmax_'+name]+raw_pad)/max(se,1.e-8),alpha=k['alpha_pw'])*se
            lo,hi=b['pt_'+name]-hw,b['pt_'+name]+hw
        entries.append(dict(common,method=m,lo=lo,hi=hi,width=hi-lo,hit=int(lo<=ref[c]<=hi),
                   unadjusted_width=z['w_'+m],extra_FLCI_bias=raw_pad))
    emit(fl,dict(signature=tag,entries=entries))
    return entries
def summarize(rows):
    from coverage_ledger import count_hits
    assert len(set((r['method'],r['case'],r['trial']) for r in rows))==len(rows)==600
    table(target/'matched_trials.csv',rows);results=[]
    for j,c in enumerate(cases):
        arms={}
        for m in ['k1','k2','flci_split','flci_nosplit','obu_coarse']:
            arm=sorted([r for r in rows if r['case']==c and r['method']==m],key=lambda r:r['trial'])
            hits=count_hits(arm)
            assert hits==sum(r['hit'] for r in arm)
            arms[m]=np.array([r['width'] for r in arm])
            results.append(dict(case=c,arm=m,truth=arm[0]['truth'],hits=hits,mean_width=arms[m].mean(),
                 sd_width=arms[m].std(ddof=1),mean_unadjusted=np.mean([r['unadjusted_width'] for r in arm])))
        for result in results[-5:]:
            w=arms[result['arm']]
            result.update(k2_narrower=int(np.sum(arms['k2']<w)),k2_gain_pct=100*(1-arms['k2'].mean()/w.mean()))
        print(c,[(r['arm'],round(r['mean_width'],5),r['hits']) for r in results[-5:]],flush=True)
    table(target/'matched_summary.csv',results)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--jobs',type=int,default=3);args=a.parse_args()
    select_version('corrected')
    import run_inpac_final_closures as fc
    fc.BASE=old
    emit(target/'locked_calibration.json',fc.compute_strict_nonasymp_crn())
    import multiprocessing as mp
    with ProcessPoolExecutor(args.jobs,mp_context=mp.get_context("spawn"),initializer=init) as ex:
        series=[]
        for r in ex.map(job,[(j,t) for t in range(20) for j in range(6)]):series.extend(r)
    summarize(series)
