"""Figure 1 and S4/S14. Use actual fit IDs. Keep the S4-vs-S14 distinction."""
from lab import *
import baseline_data as D
import time
select_version('historical')
import inpac_certifier_core as C
def engine():
    text=(old/'run_inpac_real_cpp_showdown.py').read_text(encoding='utf8')
    h=text[text.index('BIN_EDGES ='):text.index('def _run_omnifold_point_only')]
    source=text[text.index('    # 4. Ours Certified Bands'):text.index('    return {\n        "rname": rname')]
    assert source.count('for j in range(13):')==1
    g=dict(vars(C),np=np,time=time)
    # The driver receives the already ordered rows, so it cannot draw another set.
    head="""
def evaluate(X32,Y32,Y2_16,Yq,sd_y_global,cfg):
    B,B_kl,eps1,eps2,lqm_prior=(cfg[k] for k in ('B','B_kl','eps1','eps2','lqm_prior'))
    N_CALLS=len(X32)
    X16,Y1_16=X32[:M_PAIR],Y32[:M_PAIR]
    H32=eval_13_functionals(X32)
    H16=H32[:M_PAIR]
"""
    exec('from __future__ import annotations\n'+h+head+source.replace('for j in range(13):','for j in range(10):')+'    return bands\n',g)
    return g['evaluate']
def run():
    D.initialize();fn=engine()
    sd=D.N['Y1'].std(axis=0,ddof=1)
    for label in (sys.argv[1:] or ['S4','S14']):
        for tr in range(5):
            X,Y,Y2,q,ref,ids=D.grab(label,tr)
            a=load(out/'04'/'main'/f'{label}_{tr}_20.json')
            assert all(v==a[k] for k,v in ids.items())
            arc=D.T['regimes'][cases[3]]['trials'][tr]
            for radius in [.0979,.08]:
                for size in [32000,16000]:
                    path=out/'04'/'bands'/f'{label}_{tr}_{size}_{radius}.json'
                    if path.exists():
                        assert load(path)['mc']==ids['mc']
                        continue
                    start=time.time()
                    cfg=dict(D.T['meta']['budgets'][cases[3]],B_kl=radius)
                    bands=fn(X[:size],Y[:size],Y2,q,sd,cfg)
                    checks={};record={}
                    for key in ('Archival_k1','LQM_W2_k2','L2_W1_k2'):
                        lo,hi=[np.asarray(bands[key][k][:10]) for k in ('lo_sim','hi_sim')]
                        assert np.all(np.isfinite(hi+lo)) and np.all(lo<=hi)
                        record[key]=dict(lo=lo,hi=hi)
                        if label=='S4' and size==32000 and radius==.0979:
                            checks[key]=max(np.abs(np.asarray(arc[key][nm])[:10]-v).max() for v,nm in [(lo,'lo_sim'),(hi,'hi_sim')])
                            assert checks[key]<1e-7
                        if size==16000 and key!='Archival_k1':
                            prev=load(out/'04'/'bands'/f'{label}_{tr}_32000_{radius}.json')['record'][key]
                            assert np.allclose(lo,prev['lo'],rtol=0,atol=1e-10) and np.allclose(hi,prev['hi'],rtol=0,atol=1e-10)
                    emit(path,dict(ids,n_distinct_k1=size,actual_k1_order=ids['mc'] if size==32000 else digest(np.random.default_rng(ids['sim_seed']).permutation(len(D.N['X']))[:16000]),
                         n_distinct_k2=16000,truth=D.target_vectors(ref)[:,:10].mean(0),config=cfg,
                         record=record,max_vs_archive=checks,source_hash=[sha(C.__file__),sha(old/'run_inpac_real_cpp_showdown.py')]))
                    print(label,tr,size,radius,checks,round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
