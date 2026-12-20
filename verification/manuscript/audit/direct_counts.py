"""Replay the saved cross-ablation driver in full. No editing of the 100 native jobs."""
from lab import *
from concurrent.futures import ProcessPoolExecutor
import argparse,time
dest=out/'01'
dest.mkdir(exist_ok=True)
def init():
    global p,fc,N,O,settings,archive,alpha,Ep,run_id
    select_version('historical')
    import run_inpac_p0_p1_closure as p
    import run_inpac_final_closures as fc
    import inpac_certifier_core as core
    for mod in [p,fc,core]:
        assert Path(mod.__file__).parent.resolve()==old.resolve()
    N,O=inputs();O[3]=mix(O[0],O[3]);O.append(O[4])
    a=N['X'];b=N['Y1'];z=N['Y2'];s=np.maximum(np.std(b,axis=0,ddof=1),1e-6)
    truth={c:p.eval_13_functionals(np.vstack([a,d['X']]) if c==cases[0] else d['X']).mean(0) for c,d in zip(cases,O)}
    payload=dict(X_nom=a,Y1_nom=b,Y2_nom=z,sd_y=s,Y_obs_pools={c:q['Y'] for c,q in zip(cases,O)},truth_vecs=truth)
    p._G.update(payload)
    fc._G.update(payload,Y_obs_pool=O[-1]['Y'],X_obs_pool=O[-1]['X'])
    settings=data('k2_delphes_showdown')['meta']['budgets']
    f=data('final_closures')['closure_A_nonasymp_crn'];Ep=f['exact_betting_supermartingale'];alpha=.05-2*f['delta_crn']
    files=[old/Path(mod.__file__).name for mod in [p,fc,core]]+[old/'prod_data'/f'{k}.npz' for k in ('nom_monash_k2','obs_closure_monash','obs_a14','obs_herwig7','obs_zw_signal','obs_herwig7_jes25')]
    run_id=hashlib.sha256((''.join(sha(f) for f in files)+str(settings)+str(Ep)+str(alpha)).encode()).hexdigest()
def one(job):
    j,tr=job;c=cases[j];ci=out/'01'/'trial_records'/f'{j:02}_{tr:02}.json'
    if ci.exists():
        z=load(ci)
        if z['fingerprint']!=run_id:raise ValueError("Input or code hash mismatch")
        return z
    start=time.time()
    if j==5:
        kw=(tr,.376,Ep['eps1_P_cert'],Ep['eps2_P_cert'],alpha)
        x,y=observe(fc._run_r5_trial,(kw,),['idx32','idxQ','lo1','hi1','lo2','hi2','t_true'])
        truth=y['t_true'];bounds=[(y['lo1'],y['hi1']),(y['lo2'],y['hi2'])]
        hits=[x['cov_k1'],x['cov_k2']]
        seed=30000+173*tr+sum(map(ord,c))%997
    else:
        cfg={k:settings[c][k] for k in ('B','eps1','eps2')}
        x,y=observe(p._run_cross_ablation_trial,((c,tr,cfg,False),),['idx32','idxQ','c1','c2','tv','scale','j','alpha_pw'])
        assert y['j']==12 and y['scale']==160 and y['alpha_pw']==.05
        truth=y['tv']*160
        bounds=[(y[m][.05]['lo']*160,y[m][.05]['hi']*160) for m in ('c1','c2')]
        hits=[x['cov_k1_meanM'],x['cov_k2_meanM']]
        seed=10000+137*tr+sum(map(ord,c))%997
    observed=O[j]['uid'][y['idxQ']];sim=y['idx32']
    assert len(np.unique(sim))==32000 and len(np.unique(observed))==12000
    t=np.clip(O[j]['X'][:,0] if j else np.concatenate([N['X'][:,0],O[0]['X'][:,0]]),0,160).mean()
    if abs(truth-t)>1e-10:raise ValueError('inconsistent reference')
    rows=[]
    for k,((lo,hi),h) in enumerate(zip(bounds,hits),1):
        assert lo<=hi and (lo<=truth<=hi)==bool(h)
        w=hi-lo
        native=x[f'decomp_k{k}_m']['total'] if j<5 else x[f'w_k{k}']
        if abs(w-native)>1e-9:raise ValueError('inconsistent width')
        rows.append(dict(case=c,trial=tr,method=f'k{k}',driver='P0P1' if j<5 else 'final_closure',seed=seed,
                         truth=truth,lo=lo,hi=hi,width=w,native_hit=int(h),mc_order=digest(sim),
                         target_order=digest(observed),**folds(sim,observed)))
    r={'fingerprint':run_id,'rows':rows,'raw':x,'elapsed_s':time.time()-start}
    emit(ci,r);return r
def collect(records):
    import math
    table(dest/'paired_direct.csv',[r for a in records for r in a['rows']])
    ref=read(prior/'sensitivity'/'S56_seed_check_server.csv')+[r for r in read(prior/'historical'/'S56_paired_server.csv') if r['case']==cases[-1]]
    lookup={(r['case'],int(r['trial']),r['method']):r for r in ref}
    assert len(ref)==len(lookup)==240
    summary=[]
    for j,c in enumerate(cases):
        items=[r for r in records if r['rows'][0]['case']==c]
        assert len(items)==20
        flags=[]
        for k in [1,2]:
            a=sorted((r['rows'][k-1] for r in items),key=lambda r:r['trial'])
            assert [r['trial'] for r in a]==list(range(20))
            changes=[]
            for r in a:
                z=lookup[c,r['trial'],r['method']]
                for q in ['target_order','mc_order']:assert r[q]==z[q]
                changes.extend(abs(float(z[q])-r[q]) for q in ('lo','hi','truth'))
            summary.append(dict(case=c,method=f'k{k}',truth=a[0]['truth'],n=len(a),width=np.mean([r['width'] for r in a]),
                hits=sum(r['lo']<=r['truth']<=r['hi'] for r in a),min_slack=min(min(r['truth']-r['lo'],r['hi']-r['truth']) for r in a),
                native_hit_count=sum(r['native_hit'] for r in a),largest_vs_prior=max(changes)))
        if j<5:
            p0=data('p0_p1_closure')['regimes'][c]
            print(c,summary[-1],flush=True)
            for v in ['cov_k2_pw10','cov_k2_sim10','cov_k2_meanM']:
                assert abs(np.mean([a['raw'][v] for a in items])-p0['cert_20tr'][v])<1e-10
    table(dest/'count_summary.csv',summary)
    assert max(s['largest_vs_prior'] for s in summary)<1e-7
    print('checked',len(summary),max(s['largest_vs_prior'] for s in summary),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--jobs',type=int,default=3);args=a.parse_args()
    start=time.time()
    jobs=[(j,i) for i in range(20) for j in [0,1,2,3,4,5]]
    with ProcessPoolExecutor(args.jobs,initializer=init) as p:
        rs=[]
        for x in p.map(one,jobs):
            rs.append(x)
            if len(rs)%6==0:print(len(rs),round(time.time()-start,2),flush=True)
    collect(rs)
