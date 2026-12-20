"""Recover the truth-informed KL radius and compare empirical generator differences."""
from lab import *
import baseline_data as D
select_version('historical')
import inpac_certifier_core as C
import run_inpac_real_cpp_showdown as A
import torch
torch.set_num_threads(1)
where=out/'04'/'generator'
def main():
    D.initialize()
    audit=D.T['meta']['div_audit'][cases[3]]
    k=C.estimate_empirical_6d_divergence(D.N['X'][:24000],D.primary['X'],seed=42)
    a=round(max(.08,1.25*k['B_kl_6d']),4)
    assert a==.0979 and round(max(.45,1.2*k['B_chi2_6d']),3)==.465
    print(k,a,flush=True)
    emit(where/'KL_input.json',dict(archive=audit,recomputed=k,used=a,floor=.08,scale=1.25,seed=42,
        nominal=digest(D.N['X'][:24000],'<f8'),target=digest(D.primary['X'],'<f8')))
    hw=get('obs_herwig7');tune=get('obs_a14')
    hist=D.T['meta']['atlas_2gen_syst_bsm']
    def one(x,y,q,s):
        return A._run_omnifold_point_only(q,x,y,A.eval_13_functionals(x),epochs=12,seed=s)
    q=D.primary['Y'][:12000]
    legacy=[one(x,y,q,s) for x,y,s in [(D.N['X'][:16000],D.N['Y1'][:16000],9901),
            (hw['X'],hw['Y'],9902),(tune['X'],tune['Y'],9903)]]
    h,a=[np.abs(x-legacy[0]) for x in legacy[1:]]
    err=max(np.max(abs(v-hist[z])) for v,z in [(h,'hw_diff'),(a,'a14_diff')])
    print('historical generator envelope',err,len(hw['X']),len(tune['X']),flush=True)
    emit(where/'legacy.json',dict(archive=hist,estimates=legacy,hw=h,a14=a,max_error=err,obs=digest(D.primary['uid'][:12000]),seeds=[9901,9902,9903]))
    for l in (sys.argv[1:] or ['S4','S14']):
        for i in range(5):
            path=where/f'{l}_{i}.json'
            if path.exists():continue
            x,y,_,q,truth,ids=D.grab(l,i)
            n=min(len(hw['X']),len(tune['X']),16000)
            # A common seed within each triplet removes initialization as a between-generator change.
            sd=41100+i;g=np.random.default_rng(91100+i)
            ih=g.permutation(len(hw['X']))[:n];it=g.permutation(len(tune['X']))[:n]
            v=one(x[:n],y[:n],q,sd);w=one(hw['X'][ih],hw['Y'][ih],q,sd);z=one(tune['X'][it],tune['Y'][it],q,sd)
            delta=np.maximum(np.abs(v-w),np.abs(v-z))
            emit(path,dict(ids,arm_n=n,seed=sd,nominal=v,hw=w,a14=z,hw_order=digest(ih),tune_order=digest(it),
                delta=delta,truth=A.eval_13_functionals(truth).mean(0)))
            print(l,i,n,delta[:10].mean(),flush=True)
if __name__=='__main__':main()
