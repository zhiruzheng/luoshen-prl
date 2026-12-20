"""Rebuild the additional V7 frontier counts using the archived V7 sampler."""
from lab import *
import time,inspect
from threadpoolctl import threadpool_limits
select_version('historical')
import run_inpac_v7_prl_polish as v
dst=out/'08'
def setup():
    nominal,dataq=inputs();a,b,c=dataq[0],dataq[2],dataq[3]
    q=np.random.default_rng(777);ix=q.choice(len(a['Y']),10200,False);iw=q.choice(len(c['Y']),1800,False)
    src=dict(R1=a,R3=b,R4={k:np.concatenate([a[k][ix],c[k][iw]]) for k in ('Y','uid')})
    v._init_worker_a(dict(X_nom=nominal['X'],Y1_nom=nominal['Y1'],Y2_nom=nominal['Y2'],
                         sd_y=np.std(nominal['Y1'],axis=0,ddof=1),**{'Y_'+k.lower():p['Y'] for k,p in src.items()}))
    return src,nominal,a,b,c
def main():
    src,n,a,b,c=setup()
    cf=release/'results/real_cpp_v7_prl_polish.json'
    old=load(cf)['block_a_B_frontier']
    assert old['B_grid']==v.B_GRID and old['B_anchors_3']==v.B_ANC_3
    modules=[v,sys.modules['inpac_certifier_core'],sys.modules['run_inpac_step1_autopsy_and_obs_k2']]
    ids={Path(m.__file__).name:sha(m.__file__) for m in modules}
    assert all(Path(m.__file__).parent==globals()['old'] for m in modules)
    cfg=dict(inputs=ids,summary=sha(cf),truths=old['truths'],observations=old['by_obs'])
    rows=[];trials=[];start=time.time()
    for obs,contents in old['by_obs'].items():
        def target(d):
            h,scale,_=v.eval_obs(d['X'],obs)
            return float(h.mean())*scale
        ref={'R1':target(a),'R3':target(b),'R4':.85*target(a)+.15*target(c)}
        assert all(abs(ref[k]-old['truths'][obs][k])<1e-10 for k in ref)
        for name in ('R1','R3','R4'):
            for j in range(20):
                seed=88000+137*j+sum(map(ord,obs+'_'+name))%991
                rng=np.random.default_rng(seed);mc=rng.permutation(len(n['X']))[:32000]
                m=len(src[name]['Y'])
                q=rng.permutation(m) if name=='R4' else rng.choice(m,12000,False)
                t,k=observe(v._job_block_a,((obs,name,j),),['idx32','Yq'])
                assert np.array_equal(mc,k['idx32']) and np.array_equal(k['Yq'],src[name]['Y'][q])
                assert tuple(t[:3])==(obs,name,j)
                sig=dict(obs=obs,scenario=name,trial=j)
                u=src[name]['uid'][q]
                trials.append(dict(**sig,seed=seed,mc=digest(mc),target=digest(u),**folds(mc,u)))
                for B in v.B_GRID:
                    z=t[3][str(B)]
                    rows.append(dict(**sig,B=B,truth=ref[name],**z))
            print(obs,name,len(rows),round(time.time()-start,1),flush=True)
    assert len(rows)==1920 and len(trials)==240
    emit(dst/'frontier_archive.json',cfg);table(dst/'frontier_trials.csv',trials);table(dst/'frontier_endpoints.csv',rows)
if __name__=='__main__':
    with threadpool_limits(1):main()
