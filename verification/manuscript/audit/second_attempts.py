"""Compare equal numbers of detector attempts, with no filter on acceptance."""
from new_data import *
select_version('release')
import run_inpac_v3_final_audit as driver
import inpac_certifier_core as core
from threadpoolctl import threadpool_limits
import time
assert sha(driver.__file__)=='ed23472378df965c185a59809dd5f88d915be03bbc06aa7ec65a37e54285ebca'
assert sha(core.__file__)=='fb75cf51b990c7b14b4558d39444646c0439267e8d3ed37f43840d934575fe9b'
source=out/'03/blocks'
dest=out/'08'
ledger=read(source/'shards.csv')
tasks={r['name']:r for r in ledger}
assert len(tasks)==len(ledger)==840
seen=set()
class MissingSpline(core.C2FlatAdditiveSpline):
    """A measured jet gets the original spline. A missing jet gets zero."""
    @classmethod
    def create(cls,Y_ref,n_inner_per_dim=(14,5,8,8,6,4),sd_y=None):
        ok=Y_ref[:,-1]==1
        assert len(Y_ref)==4000 and Y_ref.shape[1]==7
        valid=Y_ref[ok,:6]
        sd=np.maximum(valid.std(0,ddof=1),1e-6)
        assert np.array_equal(sd,sd_y)
        return super().create(valid,n_inner_per_dim,sd)
    def design_mats(self,Y,need_derivs=True):
        ok=Y[:,-1]==1
        A,L,K=super().design_mats(Y[:,:6],need_derivs)
        for a in [A,*L,*K]:a[~ok]=0.
        return A,L,K
    def exact_bounds(self,w):
        (a,b),lg,beta=super().exact_bounds(w)
        return (min(a,0),max(b,0)),lg,beta
def data_set(i,cut,role):
    key=('a' if role=='alt' else 'r')+f'{i:02d}_{cut}_{role}_'
    chunks=[]
    def view(y,has):
        m=np.where(has[:,None],y,0.)
        return np.column_stack([m,has]).astype('f8')
    for name in sorted(k for k in tasks if k.startswith(key)):
        z=tasks[name];seen.add(name)
        path=fresh/('supplemental' if role=='alt' else 'nominal')/(name+'.npz')
        assert sha(path)==z['features']
        with np.load(path,allow_pickle=False) as u:
            f=u['has']
            assert f[:,0].all() and len(f)==int(z['n'])
            a=dict(uid=int(z['gen'])*10000+np.arange(len(f),dtype=np.int64),X=u['X'].astype('f8'),
                   Y=view(u['Y'],f[:,1]))
            ok=f[:,1]
            if role=='sim':
                a['Y2']=view(u['Y2'],u['has2'])
                ok=ok & u['has2']
            assert ok.sum()==int(z['kept']) and all(np.isfinite(v).all() for v in a.values())
            chunks.append(a)
    z={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    assert len(z['X'])=={'sim':36000,'bg':16400,'alt':16400,'zw':3000,'ref':3200}[role]
    ok1=z['Y'][:,-1].astype(bool);ok2=z['Y2'][:,-1].astype(bool) if role=='sim' else np.ones_like(ok1)
    status=dict(trial=i,cut=cut,role=role,raw=len(ok1),truth=len(ok1),first_lost=int((~ok1).sum()),
        second_lost=int((~ok2).sum()),first_only=int((ok1&~ok2).sum()),second_only=int((~ok1&ok2).sum()),
        neither=int((~ok1&~ok2).sum()) if role=='sim' else None,
        selected=int((ok1&ok2).sum()),raw_hash=digest(z['uid']))
    return z,status
def mixture(a,b,i,cut):
    rng=np.random.default_rng([20261220,714,cut,i])
    signal=rng.random(12000)<.15
    n=int(signal.sum())
    if n>len(b['X']) or len(signal)-n>len(a['X']):return None
    it=rng.permutation(len(a['X']))[:12000-n];iw=rng.permutation(len(b['X']))[:n]
    dest={}
    for k in a:
        u=np.empty((12000,)+a[k].shape[1:],dtype=a[k].dtype)
        u[signal]=b[k][iw];u[~signal]=a[k][it];dest[k]=u
    dest['signal']=signal
    return dest
def analyze(i,cut,tag,n,t):
    case=cases[{'R1':0,'R2':1,'R4':3}[tag]]
    B=.465 if tag=='R4' else .376
    seed=30000+173*i+sum(map(ord,case))%997
    rng=np.random.default_rng(seed);ix=rng.permutation(len(n['uid']))[:32000]
    if t is None:return dict(trial=i,cut=cut,scenario=tag,empty=1,lo1=0,lo2=0,hi1=160,hi2=160,
        w1=160.,w2=160.,win=0,hit1=1,hit2=1)
    j=rng.permutation(len(t['uid']))[:12000]
    assert len(ix)==32000 and len(j)==12000
    g=n['Y'][ix[:4000]];valid=g[:,-1]==1
    sd=np.maximum(g[valid,:6].std(0,ddof=1),1e-6)
    driver._G.update(X_nom=n['X'],Y1_nom=n['Y'],Y2_nom=n['Y2'],sd_y=sd,
                     Y_obs_pools={case:t['Y']})
    conf=dict(B=B,eps1=0.,eps2=0.,alpha_pw=.05)
    def once():
        return observe(driver._run_paired_width_trial,((case,i,conf),),
               ['idx32','idxQ','c1','c2','br1','br2','g1c','g2c','gs1c','gqc','gqc1'])
    a,tmp=once()
    assert np.array_equal(ix,tmp['idx32']) and np.array_equal(j,tmp['idxQ'])
    assert all(tmp['br'+s]['g_range'][0]<=0<=tmp['br'+s]['g_range'][1] for s in ('1','2'))
    m1=n['Y'][ix,-1]==0;m2=n['Y2'][ix[:16000],-1]==0;mq=t['Y'][j,-1]==0
    for key,mask in [('g1c',m1[4000:16000]),('g2c',m2[4000:]),('gs1c',m1[8000:]),
                     ('gqc',mq[3000:]),('gqc1',mq[3000:])]:
        assert np.all(tmp[key][mask]==0.)
    # Independently dispatch the single arm without supplying any second view.
    # Shuffling the second view as a negative control can make the paired
    # confidence set empty and prevents the combined driver reaching k=1.
    g0=MissingSpline.create(n['Y'][ix[:4000]],sd_y=sd)
    train,d1,d2=g0.design_mats(n['Y'][ix[:8000]])
    ev=g0.design_mats(n['Y'][ix[8000:]],False)[0]
    tq,dq,_=g0.design_mats(t['Y'][j[:3000]])
    cq,cdq,_=g0.design_mats(t['Y'][j[3000:]])
    h=np.clip(n['X'][ix,0],0.,160.)/160.
    br=g0.fit_s1_bridge(h[:8000],train,tq,dq,g0.precompute_training_gram_k1(train,d1,d2),
        B=B,eps1=0.,eps2=0.,transport_mode='auto',m_cert=24000,nQ_cert=9000,alpha=.05)
    w=br['w']
    q1,q2=g0.eval_val_and_grad_sq(tq,dq,w)
    v1,v2=g0.eval_val_and_grad_sq(cq,cdq,w)
    c=core.certify_archival_s1_coupled('chi2_zeroslack',h[8000:],ev@w,v1,v2,h[:8000],train@w,q1,q2,
        br['g_range'],br['L_g'],br['beta_g'],B,0.,0.,transport_mode=br['mode'])[.05]
    assert c==tmp['c1'] and np.array_equal(w,tmp['br1']['w'])
    truth=float(np.clip(t['X'][j,0],0,160).mean())
    mc=n['uid'][ix];obs=t['uid'][j]
    assert len(np.unique(np.r_[mc,obs]))==44000
    signals=t.get('signal',np.zeros(len(t['X']),bool))[j]
    q=dict(trial=i,cut=cut,scenario=tag,empty=0,B=B,truth=truth,seed=seed,mc=digest(mc),q=digest(obs),**folds(mc,obs),
           k1_calls=len(ix),k2_calls=2*len(m2),n_obs=len(j),scale_records=int(valid.sum()),sd_sha=digest(sd,'<f8'),
           k1_missed=int(m1.sum()),k2_missed=int(m1[:16000].sum()+m2.sum()),q_missed=int(mq.sum()),
           sig_tr=int(signals[:3000].sum()),sig_ce=int(signals[3000:].sum()),single_check=1)
    for k in ('1','2'):
        c=tmp['c'+k];lo,hi=c['lo']*160,c['hi']*160
        assert lo<=hi and abs(hi-lo-a['w_k'+k])<1e-10
        q['lo'+k]=lo;q['hi'+k]=hi;q['w'+k]=hi-lo;q['hit'+k]=int(lo<=truth<=hi)
    return dict(**q,diff=q['w1']-q['w2'],win=int(q['w1']>q['w2']))
def main():
    driver.C2FlatAdditiveSpline=MissingSpline
    rows=[];rec=[];start=time.time()
    for i in range(20):
        for cut in (180,210):
            pool={}
            for role in ['sim','bg','zw','ref']+(['alt'] if cut==180 else []):
                p,status=data_set(i,cut,role)
                pool[role]=p;rec.append(status)
            ids=np.concatenate([p['uid'] for p in pool.values()])
            assert len(np.unique(ids))==len(ids)
            bg=pool['bg'];sg=pool['zw']
            for name,t in [('R1',bg),('R4',mixture(bg,sg,i,cut))]+([('R2',pool['alt'])] if cut==180 else []):
                rows.append(analyze(i,cut,name,pool['sim'],t))
        print(i,len(rows),sum(x['win'] for x in rows),round(time.time()-start,1),flush=True)
    assert len(rows)==100 and len(rec)==180 and len(seen)==840
    assert len(set(x['gen'] for x in ledger))==840
    table(dest/'attempt_eligibility.csv',rec);table(dest/'attempt_trials.csv',rows)
if __name__=='__main__':
    with threadpool_limits(1):main()
