"""Replay only the eight-split factorial in the recovered production driver."""
from lab import *
import argparse, itertools, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
regimes=['R1_Closure','R2_A14','R3_Herwig7','R4_BoostedW_15pct','R5_Herwig7_JES25']
obskeys=regimes[:3]+['ZW_sig',regimes[4]]
def init():
    global h,control
    from threadpoolctl import threadpool_limits
    select_version('historical')
    import run_inpac_profli_closure as h
    control=threadpool_limits(1)
    files={r['id']:r['sha256'] for r in read(out/'00/input_ids.csv')}
    for p in ('run_inpac_profli_closure.py','inpac_certifier_core.py','run_inpac_p0_p1_closure.py'):
        assert sha(old/p)==files[p]
    assert Path(h.__file__).resolve()==(old/'run_inpac_profli_closure.py').resolve()
    x,t=inputs();obs={k:{j:v[j] for j in ('X','Y')} for k,v in zip(obskeys,t)}
    truth={k:h.eval_H(v['X']).mean(0) for k,v in obs.items()}
    truth[regimes[3]]=.85*truth[regimes[0]]+.15*truth['ZW_sig']
    pay={'X_nom':x['X'],'Y1_nom':x['Y1'],'Y2_nom':x['Y2'],'sd_y':np.maximum(np.std(x['Y1'],axis=0,ddof=1),1.e-6),'obs':obs,'truths':truth}
    h._init_worker(pay)
def trial(job):
    k,i=job
    seed=71000+313*i+sum(map(ord,k))%991
    rng=np.random.default_rng(seed)
    mc=rng.permutation(len(h._G['X_nom']))[:32000]
    y=h._sample_obs(k,rng)
    tag=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    rn,tr,value=h._run_part1_trial((k,i))
    assert (rn,tr)==job and len(value)==5
    mu=h._G['truths'][k]
    return [dict(case=k,trial=i,seed=seed,mc32=tag(mc.astype('<i8')),obs12=tag(y.astype('<f8')),
                 arm=arm,mass_truth=mu[11],window_truth=mu[10],**v) for arm,v in value.items()]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',default=3,type=int)
    args=p.parse_args()
    path=out/'08'/'S2_trials.csv'
    results={}
    with ProcessPoolExecutor(args.jobs,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        fut=[pool.submit(trial,t) for t in itertools.product(regimes,range(8))]
        for f in as_completed(fut):
            r=f.result()
            k,i=r[0]['case'],r[0]['trial']
            results[k,i]=r
            print(len(results),k,i,[round(d['W1'],4) for d in r],flush=True)
    assert len(results)==40
    table(path,[rec for k in sorted(results) for rec in results[k]])
