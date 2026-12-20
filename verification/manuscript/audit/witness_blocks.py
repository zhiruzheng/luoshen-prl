"""Frozen-tilt experiment. Primary fit independent of all newly generated events."""
from new_data import *
import collections,math,warnings,time
from threadpoolctl import threadpool_limits
from scipy.optimize import brentq
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
select_version('historical')
import run_inpac_q4_info_limit_audit as lib
import run_inpac_p0_p1_p2_ult_audit as w
targets={'bounded':.46631479836614975,'bootstrap':.5394229008648377}
rootw=out/'witness'
def response(z1,z2,c,s):
    a=np.exp(c*(s*z1-3.5));b=np.exp(c*(s*z2-3.5))
    assert max(a.max(),b.max())<=1
    r=(a+b)/2
    return a,b,r,float(np.sqrt(max(0.,(a*b).mean()/r.mean()**2-1)))
def ratio_lower(a,h,delta,bet=.95):
    # At the true normalized mean, E[prod(1+bet*a*(h-t))]=1.
    assert len(a)==len(h) and np.min(a)>0 and np.max(a)<=1 and np.min(h)>=0 and np.max(h)<=1 and 0<bet<1
    lo=0.;hi=1.
    for _ in range(60):
        mid=(lo+hi)/2.
        if float(np.log1p(bet*a*(h-mid)).sum())>=-math.log(delta):lo=mid
        else:hi=mid
    return max(0.,lo-1.e-12)
def metric(h,y1,y2,c,delta=.05/16):
    up,_,vp,rp=response(y1,y2,c,1)
    um,_,vm,rm=response(y1,y2,c,-1)
    plus=h@vp/vp.sum();minus=h@vm/vm.sum()
    influence=vp*(h-plus)/vp.mean()-vm*(h-minus)/vm.mean()
    lower=ratio_lower(vp,h,delta);upper=1-ratio_lower(vm,1-h,delta)
    e= w.nonasymp_eb_b_ucb
    return dict(n=len(h),c=c,plus=plus*160,minus=minus*160,gap=(plus-minus)*160,gap_se=influence.std(ddof=1)*160/np.sqrt(len(h)),
        plus_lower=lower*160,minus_upper=upper*160,gap_lower=160*(lower-upper),plus_B=rp,minus_B=rm,
        plus_B_upper=e(y1,y2,c,1,delta),minus_B_upper=e(y1,y2,c,-1,delta),delta=delta,
        gap_first=160*(up@h/up.sum()-um@h/um.sum()),ess_plus=vp.sum()**2/(vp@vp),ess_minus=vm.sum()**2/(vm@vm))
def apply(model,x,y):
    mu,sd,centers,gamma,beta,offset,avg,scale=model
    a=lib.UniversalKernel6D(mu,sd,centers,list(gamma))
    h=np.clip(x[:,0],0.,160.)/160
    pred=np.concatenate([a.design(q)@beta for q in np.array_split(y,max(1,(len(y)+1999)//2000))])
    return np.clip((h-pred-(offset[0]+y@offset[1:])-avg)/scale,-3.5,3.5)
def fit():
    a=get('nom_monash_k2')
    x,y,z=[a[k] for k in ('X','Y1','Y2')]
    perm=np.random.default_rng(20261217).permutation(len(x))
    train,fitidx,valid,test=perm[:24000],perm[:16000],perm[16000:24000],perm[24000:]
    h=np.clip(x[:,0],0.,160.)/160
    uk=lib.UniversalKernel6D.fit(y[fitidx],n_centers=220,seed=2026)
    pars=[1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1]
    beta,pen,loss=lib.fit_psd_paired_ridge(uk.design(y[fitidx]),uk.design(z[fitidx]),h[fitidx],
                uk.design(y[valid]),uk.design(z[valid]),h[valid],pars)
    a1=np.c_[np.ones(len(train)),y[train]];a2=np.c_[np.ones(len(train)),z[train]]
    g1=uk.design(y[train])@beta;g2=uk.design(z[train])@beta
    H=.5*(a1.T@a2+a2.T@a1)/len(train)+1.e-6*np.eye(7)
    r1=h[train]-g1;r2=h[train]-g2
    adj=np.linalg.solve(H,.5*(a2.T@r1+a1.T@r2)/len(train))
    v=r1-a1@adj
    model=(uk.mu,uk.sd,uk.centers,uk.gammas,beta,adj,v.mean(),v.std(ddof=1))
    u=apply(model,x[test],y[test]);b=apply(model,x[test],z[test])
    oldq=load(prior/'sensitivity/witness_extended.json')['by_radius']['B_0.465']
    fixed=[]
    for k,c in targets.items():
        m=metric(h[test],u,b,c)
        ref=oldq[{'bounded':'SplitA_frozen_UCB99_nonasymp_EB','bootstrap':'SplitA_frozen_UCB99_boot'}[k]]
        assert ref['c']==c
        err=max(abs(ref['gap_selfnorm_w1_GeV']-m['gap_first']),abs(ref['gap_sym_pair_GeV']-m['gap']))
        assert err<1.e-6
        fixed.append(dict(tilt=k,max_reconstruction_error=err,**m))
    table(rootw/'transfer_check.csv',fixed)
    md=root/'compute'/'witness_bridge.npz'
    if not md.exists():np.savez(md,*model)
    with np.load(md,allow_pickle=False) as f:
        for i,v in enumerate(model):np.testing.assert_allclose(v,f[f'arr_{i}'],rtol=0,atol=1.e-11)
    emit(rootw/'frozen.json',dict(sha=sha(md),train=digest(train),test=digest(test),ridge=pen,loss=loss,
         old_pool=sha(old/'prod_data/nom_monash_k2.npz'),estimator=sha(lib.__file__),witness=sha(w.__file__),tilts=targets))
    print('weights checked',[(r['tilt'],r['gap_first'],r['gap'],r['max_reconstruction_error']) for r in fixed],flush=True)
def get_model():
    md=root/'compute'/'witness_bridge.npz'
    assert sha(md)==load(rootw/'frozen.json')['sha']
    with np.load(md,allow_pickle=False) as q:return [q['arr_'+str(i)] for i in range(8)]
def cohort(cut,seq,model):
    allrows=[]
    for j in seq:
        z,_=load_group(f'r{j:02d}_{cut}_sim')
        x,y,b=z['X'],z['Y'],z['Y2']
        h=np.clip(x[:,0],0.,160.)/160
        allrows.append((h,apply(model,x,y),apply(model,x,b),b,z['uid'],np.ascontiguousarray(x,dtype='<f4').view('V24').ravel()))
    a=[np.concatenate(u) for u in zip(*allrows)]
    assert len(a[4])==len(np.unique(a[4]))
    return a
def weighted_auc(s,a,b):
    # Distinct latent event indices in the two roles. No diagonal pair or independent-draw fiction.
    n=len(s);assert a.min()>0 and b.min()>0 and np.isfinite(s).all()
    i=np.argsort(s,kind='stable');ss=s[i];x=a[i]/a.mean();y=b[i]/b.mean()
    start=np.r_[0,np.flatnonzero(np.diff(ss)!=0)+1];ns=np.diff(np.r_[start,n])
    def lower(w):
        z=np.add.reduceat(w,start)
        return np.repeat((np.cumsum(z)-.5*z)/n,ns)
    lx=lower(y);hy=1-lower(x)
    U=x@lx/n
    assert abs(U-y@hy/n)<1.e-9
    diag=(x@y)/(n*n)
    auc=(U-.5*diag)/(1-diag)
    effect=x*(lx-U)+y*(hy-U)
    se=effect.std(ddof=1)/np.sqrt(n)
    return auc,se
def assess(name,s,a,b):
    auc,ase=weighted_auc(s,a,b)
    x=a/a.mean();y=b/b.mean()
    l=x@s/len(s);r=y@s/len(s)
    effect=x*(s-l)-y*(s-r)
    sd=effect.std(ddof=1)/np.sqrt(len(s))
    v=np.mean(x*(s-l)**2)+np.mean(y*(s-r)**2)
    return dict(score=name,auc=auc,se_auc=ase,auc_lo=auc-1.96*ase,auc_hi=auc+1.96*ase,
                delta_score=l-r,se_delta=sd,z_for_two_12k=(l-r)/np.sqrt(v/12000) if v>0 else 0.)
def critics(x,y,yv):
    mu=x.mean(0);sd=np.maximum(1.e-6,x.std(0))
    train=(x-mu)/sd;test=(yv-mu)/sd
    yield 'raw_mass',yv[:,0],0,''
    for key,basefit in [('ridge',Ridge(alpha=1.)),('hgb',HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=31,random_state=42,early_stopping=False)),
        ('mlp',MLPRegressor(hidden_layer_sizes=(64,64),early_stopping=True,validation_fraction=.15,max_iter=150,alpha=.001,random_state=42,batch_size=512))]:
        with warnings.catch_warnings(record=True) as rec:
            basefit.fit(train,y)
            z=basefit.predict(test)
        yield key,z,int(getattr(basefit,'n_iter_',0) or 0),','.join(v.category.__name__ for v in rec)
def test(cut):
    model=get_model();tm=time.monotonic()
    tr,va=cohort(cut,range(10,13),model),cohort(cut,range(13,18),model)
    assert not np.intersect1d(tr[4],va[4]).size
    unique=np.intersect1d(tr[5],va[5]).size
    info=dict(cut=cut,n_fit=len(tr[0]),n_test=len(va[0]),overlap_uid=0,shared_X6=int(unique),train=digest(tr[4]),test=digest(va[4]))
    emit(rootw/f'fixed_split_{cut}.json',info)
    output=[];tests=[]
    for name,c in targets.items():
        a,b=tr[0],va[0]
        p,r,vp,_=response(tr[1],tr[2],c,1)
        m,r,vm,_=response(tr[1],tr[2],c,-1)
        ap=np.exp(c*(va[1]-3.5));am=np.exp(c*(-va[1]-3.5))
        gap=a@vp/vp.sum()-a@vm/vm.sum()
        def plain(h,t):
            w=np.exp(t*(h-.3))
            return h@w/w.sum()
        t=brentq(lambda q:plain(a,q)-plain(a,-q)-gap,0.,20.)
        # Shared regression target for three prespecified critics. Only second-view features at test.
        for score,pred,it,warning in critics(tr[3],p/p.mean()-m/m.mean(),va[3]):
            tests.append(dict(cut=cut,tilt=name,it=it,warning=warning,**assess(score,pred,ap,am)))
        tests.append(dict(cut=cut,tilt=name,it=0,warning='',**assess('mass_tilt_control',va[3][:,0],np.exp(t*b),np.exp(-t*b))))
        z=metric(b,va[1],va[2],c)
        output.append(dict(cut=cut,tilt=name,train_gap=gap*160,control_strength=t,control_gap=160*(plain(b,t)-plain(b,-t)),**z))
        print(cut,name,z['gap'],z['gap_lower'],max(z['plus_B_upper'],z['minus_B_upper']),[(z['score'],z['auc']) for z in tests[-5:]],round(time.monotonic()-tm,2),flush=True)
    table(rootw/f'population_{cut}.csv',output)
    table(rootw/f'critics_{cut}.csv',tests)
def check_auc():
    q=np.array([.1,.1,.5,.6,.7,.7]);a=np.array([1,3,8,1,2,2]);b=np.array([8,7,3,2,1,1])
    u,se=weighted_auc(q,a,b)
    ind=np.arange(len(a));keep=ind[:,None]!=ind[None,:]
    wgt=np.outer(a,b)*keep;score=(q[:,None]>q[None,:])+.5*(q[:,None]==q[None,:])
    assert abs(u-np.sum(wgt*score)/wgt.sum())<1.e-12 and se>0.
if __name__=='__main__':
    with threadpool_limits(1):
        check_auc()
        if 'fit' in sys.argv:fit()
        for cut in (180,210):
            if str(cut) in sys.argv:test(cut)
