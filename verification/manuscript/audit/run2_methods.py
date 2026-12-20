"""Frozen implementations for the mean mass and W observables. Select the module version first."""
from lab import *
import inspect
from contextlib import contextmanager
from run_inpac_v3_final_audit import eval_excl_funcs
import run_inpac_v3_final_audit as v
import run_inpac_step1_autopsy_and_obs_k2 as ten
original=v._run_excl_trial
def compile_shortcut():
    # Omit unused query fits. Draw the same permutations even for skipped controls.
    src=inspect.getsource(original)
    src=src.replace('Yq = Y_pool[rng.permutation(len(Y_pool))[:N_OBS]]','pick = rng.permutation(len(Y_pool))[:N_OBS]\n        if not obs_name.startswith("R4"):continue\n        Yq = Y_pool[pick]')
    src=src.replace('for fname in ("W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mSD", "mean_mass"):','for fname in ("W_2D_mSD_smooth",):')
    src=src.replace('def _run_excl_trial(', 'def _fast_excl(')
    assert 'pick =' in src and 'for fname in ("W_2D_mSD_smooth",):' in src
    exec(src,v.__dict__)
compile_shortcut()
def H(x,tab):
    if tab==7:return eval_excl_funcs(x)['W_2D_mSD_smooth']
    h,sc,_=ten.eval_obs(x,'W_2D_smooth');return h*sc
def angles(w):
    # Use the verified terminal daughters in the HepMC record, including radiating W copies.
    if 'qq' in w:q=w['qq']
    else:q=w['meta'][:,10:]
    axis=w['genaxis']
    def dr(j):return np.hypot(q[:,j]-axis[:,0],(q[:,j+1]-axis[:,1]+np.pi)%(2*np.pi)-np.pi)
    return np.isfinite(q).all(1),(dr(1)<.8)&(dr(5)<.8)
def get_signal(k):
    w=pool(k)
    if k!='hard':
        for i in range(4):
            assert sha(base/f'axes/{k}_{i:02d}.side')==sha(base/f'regen/{k}_{i:02d}/truth.txt')
        w['qq']=np.concatenate([np.loadtxt(base/f'axes/{k}_{i:02d}.txt') for i in range(4)])
        assert np.isfinite(w['qq']).all()
    else:w['qq']=np.full((len(w['X']),8),np.nan)
    return w
def select(w,idx):
    return {k:t[idx] for k,t in w.items() if isinstance(t,np.ndarray) and len(t)==len(w['X'])}
def setup(nom,sd=None):
    x,y,z=nom['X'],nom['Y1'],nom['Y2']
    if sd is None:sd=np.maximum(y.std(0,ddof=1),1e-6)
    v._G.update(X_nom=x,Y1_nom=y,Y2_nom=z,sd_y=sd,B_sm6=.376,B_sm_7d={k:.185 for k in eval_excl_funcs(x[:1])})
    ten._G.update(X_all=x,Y1_all=y,Y2_all=z,sd_y=sd)
def mixture(bg,w,tab,forced=None):
    if forced is not None:ix,iw,j=forced
    elif tab==7:
        r=np.random.default_rng(20261216)
        ix=r.permutation(len(bg['X']))[:13600];iw=r.permutation(len(w['X']))[:2400];j=r.permutation(16000)
    else:
        r=np.random.default_rng(777)
        ix=r.choice(len(bg['X']),10200,replace=False);iw=r.choice(len(w['X']),1800,replace=False);j=np.arange(12000)
    assert len(iw)==(2400 if tab==7 else 1800) and len(j)==(16000 if tab==7 else 12000)
    x={k:np.concatenate([bg[k][ix],w[k][iw]])[j] for k in ['X','Y','uid']}
    x['is_replacement']=j>=len(ix)
    valid,both=angles(w)
    x['merged']=np.r_[np.zeros(len(ix),bool),both[iw]][j]
    x['resolved']=np.r_[np.zeros(len(ix),bool),valid[iw]][j]
    return x
def execute(tab,tr,target,r1_len=16000,r3_len=15999,slow=False):
    if tab==7:
        v._G['Y_obs_pools']=dict(zip(cases,[np.zeros((r1_len,6)),None,np.zeros((r3_len,6)),target['Y']]))
        if slow:
            result=original(tr)
        else:
            result,tmp=observe(v._fast_excl,(tr,),['pick','p_nom'])
        z=result['regimes'][cases[3]]['W_2D_mSD_smooth'];l,h=z['B6_lo95_2s'],z['B6_hi95_2s']
        seed=55000+211*tr
    else:
        ten._G['Y_r4']=target['Y'];seed=88000+137*tr+sum(map(ord,'W_2D_smooth'))%991
        z,tmp=observe(ten._run_obs_trial,(('W_2D_smooth',tr,.376),),['p_nom','Yq'])
        l,h=z['lo_k2'],z['hi_k2']
    rng=np.random.default_rng(seed);ii=rng.permutation(len(v._G['X_nom']))[:32000]
    if tab==7:rng.permutation(r1_len);rng.permutation(r3_len)
    jj=rng.permutation(len(target['Y']))[:12000]
    if not slow:
        assert np.array_equal(ii,tmp['p_nom'][:32000])
        assert (np.array_equal(jj,tmp['pick']) if tab==7 else np.array_equal(target['Y'][jj],tmp['Yq']))
    return l,h,ii,jj,seed,z
def evaluate(tab,tr,target,ref,mc_uid,**kw):
    l,h,ii,jj,seed,z=execute(tab,tr,target,**kw)
    assert np.isfinite([l,h]).all() and l<=h
    x=target['X'];truth=float(H(x,tab).mean());sig=target['is_replacement']
    row=dict(tab=tab,trial=tr,seed=seed,ref=ref,truth=truth,shift=truth-ref,lower=l,upper=h,width=h-l,margin=l-ref,exclude=int(l>ref or h<ref),
             observed_shift=float(H(x[jj],tab).mean()-ref),n_replaced=int(sig[jj].sum()),merged=int(target['merged'][jj].sum()),
             pool_merged=float(target['merged'].sum()/sig.sum()),resolved=int(target['resolved'].sum()),
             mc=digest(mc_uid[ii]),target=digest(target['uid'][jj]),**folds(mc_uid[ii],target['uid'][jj]))
    if tab==10:
        for arm in ['k1','fl_sp','fl_ns']:
            row[f'exclude_{arm}']=int(z['lo_'+arm]>ref or z['hi_'+arm]<ref)
            row[f'width_{arm}']=z['hi_'+arm]-z['lo_'+arm]
    return row
