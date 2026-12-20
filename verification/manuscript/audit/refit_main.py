"""Unmodified study baseline on CPU. Only the result logger is additional."""
from lab import *
import baseline_data as D
select_version('historical')
import time,torch
torch.set_num_threads(1)
import inpac_certifier_core as C
import run_inpac_real_cpp_showdown as A
import run_inpac_p0_p1_closure as P
def run(label,tr,nboot=20):
    f=out/'04'/'main'/f'{label}_{tr}_{nboot}.json'
    if f.exists():return
    x,y,y2,q,ref,ids=D.grab(label,tr)
    seed=500+tr if label=='S4' else 7600+tr
    tt=A.eval_13_functionals(ref).mean(0)
    H=A.eval_13_functionals(x)
    if label=='S4':
        archive=D.T['regimes'][cases[3]]['trials'][tr]
        np.testing.assert_allclose(tt,archive['theta_true'],rtol=0,atol=1e-12)
    hx=D.target_vectors(x)
    np.testing.assert_allclose(hx[:,:11],H[:,:11])
    np.testing.assert_allclose(hx[:,11],H[:,12]*160)
    tm=time.time()
    of,z=observe(C.run_omnifold_6d_mlp_bootstrap,(q,x,y,H,6,nboot,12,7,seed,10),['all_est','W_d_all','W_s_all'])
    # K=1 is a different optimization path in the historical code for trials 1-4.
    same_pt=of['pt'] if tr==0 else A._run_omnifold_point_only(q,x,y,H,n_iter=6,epochs=12,seed=seed)
    ib=C.run_ibu_1d_bootstrap(q,x,y,A.BIN_EDGES,n_iter=4,n_boot=100,seed=seed+100)
    mm,mp=C.paired_mm_kl_weights_6d(x[:16000],y[:16000],y2,q,n_steps=8)
    single,sp=P.single_mm_kl_weights_6d(x,y,q,n_steps=8)
    ptmm=(mm@H[:16000])/mm.sum();pts=(single@H)/single.sum()
    details=dict(ids,truth=tt,of_seed=seed,IBU_seed=seed+100,replicates=nboot,torch_version=torch.__version__,
        original_shape_point=same_pt,of={p:v for p,v in of.items() if p!='w0'},draws=z['all_est'],
        ib={p:v for p,v in ib.items() if p not in ['w0','weights']},paired=ptmm,single=pts,
        MC_bootstrap_digest=D.hashweights(z['W_s_all']),data_bootstrap_digest=D.hashweights(z['W_d_all']),
        code_digests={Path(module.__file__).name:sha(module.__file__) for module in (C,A,P)})
    if label=='S4':
        details['max_point_error']={k:np.max(np.abs(v-archive[k])) for k,v in [('of_pt',same_pt),('mm_pt',ptmm),('ibu_pt10',ib['pt10'])]}
        if tr==0:details['max_t0_se_error']=float(np.max(abs(of['se']-archive['of_se_t0'])))
    details['wall_s']=time.time()-tm
    emit(f,details)
    print(label,tr,nboot,details.get('max_point_error'),details.get('max_t0_se_error'),round(details['wall_s'],1),flush=True)
if __name__=='__main__':
    D.initialize()
    for p in sys.argv[1:] or ['S4','S14']:
        for tr in range(5):run(p,tr)
