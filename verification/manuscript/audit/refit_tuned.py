"""Reproduce V7 and cold-fit every R4 trial on both index contracts. Independent of precomputed bands."""
from lab import *
import argparse,time
from concurrent.futures import ProcessPoolExecutor
import baseline_data as D
variants=('OF_baseline_64_it6','OF_mlp64_ES_it3','OF_mlp128_ES_it4','OF_mlp128_ES_it6','OF_gbdt_it4','OF_gbdt_it6')
def init():
    global T
    select_version('historical')
    import run_inpac_v7_prl_polish as T
    assert Path(T.__file__).parent==old
    D.initialize()
    T._G.update(X_nom=D.N['X'],Y1_nom=D.N['Y1'],Y_r4=D.alt['Y'])
def fit(job):
    label,v,t,b=job
    path=out/'04'/'tuned'/f'{label}_{v}_{t}_{b}.json'
    if path.exists():
        u=load(path)
        assert (label,v,t,b)==(u['protocol'],u['variant'],u['trial'],u['boot']) and u['source']==sha(T.__file__)
        return None
    start=time.perf_counter()
    x,y,_,q,ref,ids=D.grab(label,t)
    seed=77000+311*t+19*(b+1)+sum(map(ord,v))%97
    base_seed=910000+1009*t+71*b if b>=0 else None
    wd=ws=None
    if b>=0:
        g=np.random.default_rng(base_seed)
        wd=g.poisson(1.,size=len(q)).astype(np.float64);ws=g.poisson(1.,size=len(y)).astype(np.float64)
    if label=='S14':
        r,inner=observe(T._job_block_c_r4,((v,t,b),),['X32','Y32','Y_r4','wd_ov','ws_ov','seed'])
        for key,ary in [('X32',x),('Y32',y),('Y_r4',q),('wd_ov',wd),('ws_ov',ws)]:
            assert np.array_equal(inner[key],ary)
        assert seed==inner['seed']
        est=np.asarray(r[3])
    else:
        weights=T._run_single_omnifold_variant(q,x,y,v,wd,ws,seed=seed)
        est=weights@T.eval_H(x)
    assert np.isfinite(est).all() and abs(est[:10].sum()-1)<1e-8
    truth=T.eval_H(ref).mean(0)
    obj=dict(ids,source=sha(T.__file__),variant=v,boot=b,fit_seed=seed,bootstrap_seed=base_seed,truth=truth,point=est,
             mc_poisson=None if ws is None else D.hashweights(ws),data_poisson=None if wd is None else D.hashweights(wd),
             width_assumptions='Data and MC Poisson only',elapsed=time.perf_counter()-start)
    emit(path,obj)
    return round(obj['elapsed'],2)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=2);ap.add_argument('--which',choices=['all','tree','mlp'],default='all')
    ap.add_argument('--permuted',action='store_true')
    args=ap.parse_args()
    v0=[v for v in variants if args.which=='all' or ('tree' if 'gbdt' in v else 'mlp')==args.which]
    jobs=[(l,v,t,b) for b in range(-1,15) for l in (['S14P'] if args.permuted else ['S14','S4']) for v in v0 for t in range(5)]
    def level(k):
        l,v,t,b=k
        return (0 if l=='S14' and (b<0 or (t==0 and v in (variants[2],variants[4]))) else 1 if b<0 else 2 if v in (variants[2],variants[4]) else 3)
    jobs.sort(key=level)
    print('planned',len(jobs),flush=True);start=time.time()
    def log_results(results):
        for i,s in enumerate(results):
            if i<4 or (i+1)%10==0:print(i+1,jobs[i],s,round(time.time()-start,2),flush=True)
    if args.workers==1:
        init()
        log_results(map(fit,jobs))
    else:
        with ProcessPoolExecutor(args.workers,initializer=init) as ex:
            log_results(ex.map(fit,jobs))
