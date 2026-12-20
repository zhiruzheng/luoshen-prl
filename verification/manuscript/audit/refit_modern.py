"""S4 Ensemble-OF, CFM, Iterative CFM. Native 15-bootstrap jobs on every primary trial."""
from lab import *
import baseline_data as D
import time
select_version('historical')
import run_inpac_modern_baselines as F
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
d=out/'04';bucket=d/'additional'
D.initialize()
case=cases[3];F._G.update(X_nom_all=D.N['X'],Y1_nom_all=D.N['Y1'],Y_obs_pools={case:D.primary['Y']})
truth=F.eval_13_functionals(D.primary['X']).mean(0)
R1=np.asarray(D.T['regimes'][cases[0]]['trials'][0]['theta_true'])[:10]
targets={'Ensemble_OF_it3_M5':'pt_eof','CFM_Unfold_6D':'pt_cfm','Iter_CFM_3it':'pt_icfm'}
def fit(tr,b):
    target=bucket/f'S4_{tr}_{b}.json'
    fingerprint=sha(F.__file__)
    if target.exists():
        z=load(target);assert z['source']==fingerprint
        return z
    key=-1 if b<0 else b+tr*15
    result,v=observe(F._run_job,((case,tr,key),),['idx32','idxQ','w_d','w_s','run_seed'])
    *_,ids=D.grab('S4',tr)
    assert ids['mc']==digest(v['idx32']) and ids['obs']==digest(D.primary['uid'][v['idxQ']])
    z=dict(ids,b=b,code_b=key,seed=v['run_seed'],data_poisson=digest(v['w_d'],'<f8'),mc_poisson=digest(v['w_s'],'<f8'),
             results=result,source=fingerprint)
    emit(target,z)
    return z
def bin_values(values,mode):
    v=np.array(values,dtype=float,copy=True)
    assert v.shape[-1]==10 and np.isfinite(v).all() and (v>=0).all()
    mass=v.sum(axis=-1,keepdims=True)
    assert np.all((0<mass)&(mass<=1.+1.e-10))
    if mode=='renormalized':v/=mass
    elif mode=='first_bin':v[...,0]+=np.maximum(0.,1.-mass[...,0])
    else:assert mode=='raw'
    if mode!='raw':assert np.max(np.abs(v.sum(axis=-1)-1))<1.e-10
    return v
def band(q,v):
    se=v.std(0,ddof=1)
    mult=max(np.quantile(np.max(np.abs(v-v.mean(0))/np.maximum(1.e-8,se),axis=1),.95),F.sp_t.ppf(.9975,len(v)-1))
    return q-mult*se,q+mult*se
def collect(a):
    archive=data('modern_baselines')['regimes'][case]
    sums=[];trials=[];support=[];sensitivity=[]
    for method,key in targets.items():
        nominal=np.array([z[0]['results'][key] for z in a])
        first=np.array([q['results'][key] for q in a[0][1:]])
        assert first.shape==(15,13) and nominal.shape==(5,13)
        old=F._summarize_method(nominal,first,truth,[0.]*5)
        ref=archive[method]
        points=[]
        for i,group in enumerate(a):
            draws=np.array([q['results'][key] for q in group[1:]])
            assert draws.shape==first.shape and all(q['trial']==i for q in group)
            series=np.vstack([nominal[i,:10],draws[:,:10]])
            # The historical flow outputs are unconstrained. The indicator bins
            # start at zero, so values below support have zero included mass.
            # Retain every raw fit and repeat the calculation under two conventions.
            for k,y in enumerate(series):
                support.append(dict(method=method,trial=i,replicate=k-1,seed=group[k]['seed'],
                       mass=float(y.sum()),deficit=max(0.,1.-float(y.sum())),**{f'p{j}':v for j,v in enumerate(y)}))
            for mode in ['renormalized','first_bin','raw']:
                clean=bin_values(series,mode);p=clean[0];lo,hi=band(p,clean[1:])
                sensitivity.append(dict(method=method,trial=i,rule=mode,
                   W1=F.w1_binned(p,truth[:10],F.BIN_EDGES),mean_width_pp=100*(hi-lo).mean(),
                   R4_hit=int(((truth[:10]>=lo)&(truth[:10]<=hi)).all()),R1_hit=int(((R1>=lo)&(R1<=hi)).all())))
            assert np.array_equal(p,nominal[i,:10])
            rec=dict(method=method,trial=i,replicates=15,mc=group[0]['mc'],target=group[0]['obs'],
                 W1=F.w1_binned(p,truth[:10],F.BIN_EDGES),mean_width_pp=100*(hi-lo).mean(),
                 R4_hit=int(((truth[:10]>=lo)&(truth[:10]<=hi)).all()),R1_hit=int(((R1>=lo)&(R1<=hi)).all()))
            points.append(rec)
            for j in range(10):trials.append(dict(**rec,bin_index=j,lo=lo[j],hi=hi[j],point=p[j],R4=truth[j],R1=R1[j]))
        sums.append(dict(method=method,old_W1=ref['W1_GeV'],W1=old['W1_GeV'],max_ptmean_diff=np.max(np.abs(np.array(old['pt_mean13'])-ref['pt_mean13'])),
           old_hits=int(round(ref['sim10_cov']*5)),old_replay_hits=int(round(old['sim10_cov']*5)),hits=sum(r['R4_hit'] for r in points),
           R1_hits=sum(r['R1_hit'] for r in points),new_width_pp=np.mean([r['mean_width_pp'] for r in points])))
    table(d/'S4_additional.csv',sums);table(d/'S4_additional_trials.csv',trials)
    table(d/'S4_histogram_mass.csv',support);table(d/'S4_support_conventions.csv',sensitivity)
    print(sums,flush=True)
if __name__=='__main__':
    start=time.time();a=[]
    for i in range(5):
        r=[]
        for b in range(-1,15):
            z=fit(i,b);r.append(z)
            print(i,b,round(time.time()-start,1),flush=True)
            if 'smoke' in sys.argv:sys.exit(0)
        a.append(r)
    assert len({q['mc_poisson'] for g in a for q in g[1:]})==75
    collect(a)
