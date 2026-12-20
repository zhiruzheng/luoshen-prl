"""Primary independent-block extension to S5, S7, S10. See fresh_design.md (539e380)."""
from new_data import *
import argparse,contextlib,time
select_version('release')
import run2_methods as R
from run_inpac_final_closures import predictable_betting_ucb as ucb
ds=out/'03'/'independent'
plan=code/'independent.jobs'
assert sha(plan)=='6da7e7eb0a137ef98282e67ec1c7c10c7581d037b438933d1114b7c7f3a73ee3' and plan.read_bytes()==(out/'plans'/plan.name).read_bytes()
def load_all(i):
    a={};notes=[];kin=[]
    for cut in [180,210]:
        for kind in ['sim','bg','zw','ref']:
            label=f'r{i:02d}_{cut}_{kind}'
            v,m=load_group(label);notes.extend(m)
            p=v['ptHat'];x=dict(cut=cut,block=i,cohort=kind,n_raw=sum(z['n'] for z in m),passed=len(p),
                n_below=int(np.sum(p<cut)),min_ptHat=p.min(),mean_ptHat=p.mean(),q50_ptHat=np.median(p),sha=digest(v['uid']))
            if kind=='zw':
                valid,both=R.angles(v)
                x.update(assigned=int(valid.sum()),merged=int(both.sum()),frac_merged=float(both.mean()),mean_ptW=v['w_kin'][:,0].mean())
            kin.append(x)
            if kind=='bg':v=R.select(v,slice(16000));assert len(v['uid'])==16000
            if kind=='sim':v['Y1']=v['Y'];assert len(v['uid'])>=34000
            if kind=='zw':assert len(v['uid'])>=2400
            if kind=='ref':assert len(v['uid'])>=2
            a[cut,kind]=v
    ids=np.concatenate([v['uid'] for v in a.values()])
    assert len(ids)==len(np.unique(ids))
    return a,notes,kin
def zero_w(v):
    # Angles are undefined for the null controls.
    q=dict(v);q['qq']=np.full((len(q['X']),8),np.nan);q['genaxis']=np.zeros((len(q['X']),2))
    return q
def null(bg,t):
    # Choose the complement of the background records used in the mixture.
    if t==7:
        ix=np.random.default_rng(20261216).permutation(16000)[:13600];n=2400
    else:
        ix=np.random.default_rng(777).choice(16000,10200,replace=False);n=1800
    q=R.select(bg,np.setdiff1d(np.arange(16000),ix))
    assert len(q['X'])>=n
    return R.mixture(bg,zero_w(q),t)
@contextlib.contextmanager
def augment(tab):
    obj=R.v if tab==7 else R.ten
    fn=obj.certify_unified_k2;extra=[]
    def wrapped(*args,**kw):
        assert 'alphas' in kw
        if abs(args[16]-.376)>1e-10:return fn(*args,**kw)
        kw['alphas']=tuple(kw['alphas'])+(.04,)
        z=fn(*args,**kw);extra.append(z[.04])
        return z
    obj.certify_unified_k2=wrapped
    try:yield extra
    finally:obj.certify_unified_k2=fn
def ref_bounds(ref,t,seed):
    h=R.H(ref['X'],t)
    assert h.min()>=0 and h.max()<=1
    return float(h.mean()),float(1-ucb(1-h,1.,.005,seed)),float(ucb(h,1.,.005,seed))
def W(i,cut,t,scenario,tar,n,reference,bounds):
    point,lo,hi=bounds
    assert len(tar['uid'])==len(np.unique(tar['uid']))
    assert not np.intersect1d(tar['uid'],reference['uid']).size
    with augment(t) as extra:r=R.evaluate(t,i,tar,point,n['uid'])
    if i==0:
        plain=R.evaluate(t,i,tar,point,n['uid'])
        assert plain==r
    assert len(extra)==1
    l,h=extra[0]['lo'],extra[0]['hi']
    assert l<=h and 0<=lo<=hi<=1
    is_sig=scenario.startswith('ZW')
    if not is_sig:
        assert not r['resolved'] and not r['merged']
        for k in ('merged','pool_merged','resolved'):r[k]=None
    r.update(cut=cut,scenario=scenario,ref_sha=digest(reference['uid']),n_ref=len(reference['uid']),ref_lo=lo,ref_hi=hi,
        lower04=l,upper04=h,joint_margin=l-hi,joint_width=h-l+hi-lo,joint_up=int(l>hi),joint_exclude=int(l>hi or h<lo),up=int(r['lower']>point),
        selected_merged=r['merged']/r['n_replaced'] if is_sig else None,tar_sha=digest(tar['uid']),assigned=bool(is_sig))
    return r
def mass(i,cut,n,target,ref,kind,key,B):
    R.v._G['Y_obs_pools']={key:target['Y']}
    cfg=dict(B=B,eps1=0.,eps2=0.,alpha_pw=.05)
    a,tmp=observe(R.v._run_paired_width_trial,((key,i,cfg),),['idx32','idxQ','c1','c2'])
    for k in [1,2]:
        for side in ('lo','hi'):a[f'{side}_k{k}']=float(tmp[f'c{k}'][side]*R.v.M_CAP)
    ix=n['uid'][tmp['idx32']];iq=target['uid'][tmp['idxQ']]
    assert not np.intersect1d(ix,iq).size and len(np.unique(iq))==12000
    m=float(np.clip(target['X'][:,0],0,160).mean())
    w=a['w_k1']-a['w_k2']
    a.update(cut=cut,scenario=kind,B=B,truth=m,truth_ref=float(np.clip(ref['X'][:,0],0,160).mean()) if kind=='R1' else None,
        diff=w,win=int(w>0),target=digest(iq),mc=digest(ix),**folds(ix,iq))
    for k in [1,2]:
        a[f'covered{k}']=int(a[f'lo_k{k}']<=m<=a[f'hi_k{k}'])
        assert abs(a[f'hi_k{k}']-a[f'lo_k{k}']-a[f'w_k{k}'])<1e-10
    return a
def block(i):
    d,notes,kin=load_all(i);mass_rows=[];signal=[]
    for cut in [180,210]:
        mc=d[cut,'sim'];n=R.select(mc,slice(2000,None))
        scale=np.maximum(mc['Y1'][:2000].std(0,ddof=1),1e-6)
        assert not np.intersect1d(mc['uid'][:2000],n['uid']).size
        R.setup(n,scale)
        b=d[cut,'bg'];ref=d[cut,'ref']
        mass_rows.append(mass(i,cut,n,b,ref,'R1',cases[0],.376))
        for t in [7,10]:
            bounds=ref_bounds(ref,t,150500+cut*1000+i*100+t)
            for sc,target in [('ZW180',R.mixture(b,d[180,'zw'],t)),('ZW210',R.mixture(b,d[210,'zw'],t)),('sameBG',null(b,t))]+([('hardBG',R.mixture(b,zero_w(d[210,'bg']),t))] if cut==180 else []):
                if t==7 and sc==f'ZW{cut}':mass_rows.append(mass(i,cut,n,target,ref,'R4',cases[3],.465))
                r=W(i,cut,t,sc,target,n,ref,bounds)
                r.update(scale=digest(mc['uid'][:2000]),sd_hash=digest(scale,'<f8'))
                signal.append(r)
    assert len(mass_rows)==4 and len(signal)==14
    return dict(block=i,W=signal,mass=mass_rows,production=notes,kin=kin)
def fingerprint():
    return hashlib.sha256(''.join(sha(x) for x in [plan,Path(__file__),code/'run2_methods.py',code/'new_data.py',Path(R.v.__file__),Path(R.ten.__file__),Path(sys.modules['inpac_certifier_core'].__file__)]).encode()).hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--stop',type=int,default=20)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    for i in range(args.first,args.stop):
        path=ds/f'block_{i:02}.json'
        if not args.smoke and path.exists():
            assert load(path)['hash']==fingerprint()
            continue
        start=time.time();v=block(i);v['hash']=fingerprint()
        if not args.smoke:emit(path,v)
        print('block',i,round(time.time()-start,1),'s',len(v['W']),len(v['mass']),sum(s['n'] for s in v['production']),flush=True)
        if args.smoke:break
