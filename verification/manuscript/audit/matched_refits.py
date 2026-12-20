"""Same 16,000 MC truth IDs across methods. Bootstrap both views as one cluster.
This is a new comparison. Historical 32k-independent MC refits are in refit_main.
"""
from lab import *
import baseline_data as D
import inspect,time
select_version('historical')
import inpac_certifier_core as C
import run_inpac_real_cpp_showdown as A
import torch
torch.set_num_threads(1)
def adapt(fn,orig,new):
    src=inspect.getsource(fn)
    assert src.count(orig)==1
    g=dict(fn.__globals__)
    exec('from __future__ import annotations\n'+src.replace(orig,new),g)
    return g[fn.__name__]
def fit(label,tr,views):
    path=out/'04'/'grouped'/f'{label}_{tr}_{views}.json'
    stamp=sha(__file__)+':'+sha(C.__file__)
    if path.exists():
        assert load(path)['version']==stamp
        return
    x,y,y2,q,ref,ids=D.grab(label,tr)
    m=16000
    x=x[:m];y=y[:m]
    phase=500+tr if label=='S4' else 7600+tr
    order=np.random.default_rng(ids['sim_seed']).permutation(len(D.N['X']))[:m]
    assert np.array_equal(x,D.N['X'][order])
    if views==2:
        x=np.concatenate([x,x]);y=np.concatenate([y,y2])
        of=adapt(C.run_omnifold_6d_mlp_bootstrap,'rng.poisson(1.0, size=(n_boot, m_s)).astype(np.float64)',
            'np.tile(rng.poisson(1.0, size=(n_boot, m_s//2)).astype(np.float64),(1,2))')
        ibu=adapt(C.run_ibu_1d_bootstrap,'rng.poisson(1.0, size=m_s).astype(float)',
            'np.tile(rng.poisson(1.0, size=m_s//2).astype(float),2)')
    else:
        of=C.run_omnifold_6d_mlp_bootstrap;ibu=C.run_ibu_1d_bootstrap
    tm=time.time()
    a,z=observe(of,(q,x,y,A.eval_13_functionals(x),6,20,12,7,phase,10),['all_est','W_d_all','W_s_all'])
    b,bi=observe(ibu,(q,x,y,A.BIN_EDGES,4,100,phase+100),['boots'])
    w=z['W_s_all'];d=z['W_d_all']
    if views==2:assert np.array_equal(w[:,:m],w[:,m:])
    assert z['all_est'].shape==(21,13) and bi['boots'].shape==(100,10)
    for v in (z['all_est'],bi['boots']):np.testing.assert_allclose(v[:,:10].sum(1),1.,rtol=0,atol=1e-9)
    obj=dict(ids,version=stamp,views=views,n_distinct=16000,calls=views*16000,actual_order=digest(order),seed=phase,
        truth=A.eval_13_functionals(ref).mean(0),of={k:v for k,v in a.items() if k!='w0'},draws=z['all_est'],ib=b,
        ibu_draws=bi['boots'],bootstrap_MC=D.hashweights(w[:,:m]),bootstrap_data=D.hashweights(d/views),elapsed=time.time()-tm)
    if views==2:
        other=load(path.with_name(f'{label}_{tr}_1.json'))
        for k in ['bootstrap_MC','bootstrap_data','actual_order','obs']:assert other[k]==obj[k],k
    emit(path,obj);print(label,tr,views,round(obj['elapsed'],1),flush=True)
if __name__=='__main__':
    D.initialize()
    for tr in range(5):
        for protocol in (sys.argv[1:] or ['S4','S14']):
            for views in [1,2]:fit(protocol,tr,views)
