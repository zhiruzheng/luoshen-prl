"""Fixed-mixture audit. No simulation, no modification of any original input.

Reads the released fb101e7 methods and the retained event features. Replay the
original and compute a separate stratified log product inside a private copy
of each certification function. Match endpoints before evaluating changes.
"""
from fresh_runs import *
import inspect
from threadpoolctl import threadpool_limits
sys.path.append(str(repo/'src'))
from stratified_betting import fixed_endpoint, fixed_weights
import inpac_certifier_core as core
dst=out/'08'
src=out/'03/blocks'
for mod,expected in [(core,'fb75cf51b990c7b14b4558d39444646c0439267e8d3ed37f43840d934575fe9b'),
                     (R.v,'ed23472378df965c185a59809dd5f88d915be03bbc06aa7ec65a37e54285ebca'),
                     (R.ten,'cc3f3c9a249af0b7e997b0cc8c308fe2075b38ec99aae0eaf572d681c3da67e6')]:
    assert sha(mod.__file__)==expected,(mod,sha(mod.__file__))
base_fits={(a['bridge'],int(a['trial'])):a for a in read(out/'03/bridge/fit.csv')}
base_mass={(int(a['trial']),a['method']):a for a in read(out/'01/paired_direct.csv') if a['case']==cases[3]}
base_w={(t,int(a['trial'])):a for t in [7,10] for a in read(prior/f'historical/S{t}_archive_1.0.csv')}
bmass={(int(a['trial']),int(a['cut']),a['scenario']):a for a in read(src/'mass_intervals.csv')}
bw={(int(a['trial']),int(a['cut']),a['scenario'],int(a['tab'])):a for a in read(src/'W_trials.csv')}
refs={(int(a['cut']),int(a['tab'])):a for a in read(src/'references.csv')}
assert list(map(len,[base_fits,base_mass,base_w,bmass,bw,refs]))==[80,40,40,100,280,4]
SEEN=[]
def capture(q):
    if q['B'] not in [.376,.465] or q['alpha']!=params['alpha']:return
    assert q['eps1']==q['eps2']==0 and q['det_c']==0 and q['nQ']==9000
    assert q['prior'] in ['chi2_zeroslack','chi2_nonneg']
    arm='k2' if 'gY1_cert' in q else 'k1'
    if params['table']!=5 and arm=='k1':return
    const=(q['B']**2/(4*q['a']) if q['prior']=='chi2_zeroslack'
           else q['t']+.5*q['eta']*(1+q['B_eff2']))
    S=q['S_ce'];G=q['G_obs_ce']
    common=dict(D=q['D'],c_s=q['c_S'],c_q=q['c_Q'],cap_s=q['M_S'],cap_q=q['M_Gs'],constant=const,delta=q['delta'])
    w0=np.full(len(G),1./len(G))
    w=fixed_weights(sigs[3000:],.15) if sigs.any() else w0
    plain=fixed_endpoint(S,G,weights=w0,**common)
    assert abs(plain['value']-q['U_raw'])<1e-10 and plain['capped']==0
    new=fixed_endpoint(S,G,weights=w,**common)
    one=dict(**params,arm=arm,side=q['sname'],m=len(S),n=len(G),B=q['B'],old_raw=q['U_raw'],
             old_D=q['D'],old_mean_g=plain['mean_g'],old_bend_q=plain['bend_q'],old_min=plain['min_factor'],
             cap_s=q['M_S'],cap_q=q['M_Gs'],c_s=q['c_S'],c_q=q['c_Q'],**new)
    SEEN.append(one)
def copied(fn):
    s=inspect.getsource(fn)
    anchor='            endpoints[sname] = float(U_raw)'
    assert s.count(anchor)==1
    s=s.replace(anchor,'            _audit(locals())\n'+anchor)
    env=dict(fn.__globals__,_audit=capture)
    exec(s,env)
    return env[fn.__name__]
def configure():
    # Local module objects only, nothing written to the released checkout.
    s=inspect.getsource(R.v._run_paired_width_trial)
    assert s.count('30000 + 173 * tr')==1
    exec(s.replace('30000 + 173 * tr','10000 + 137 * tr').replace('_run_paired_width_trial','_step1051'),R.v.__dict__)
    for obj in (R.v,R.ten):
        obj.certify_unified_k2=copied(core.certify_unified_k2)
        obj.certify_archival_s1_coupled=copied(core.certify_archival_s1_coupled)
def r2_data(i):
    a=[]
    for line in (code/'r2.jobs').read_text().splitlines():
        if not line.startswith(f'a{i:02d}_180_alt_'):continue
        file=fresh/'supplemental'/(line.split()[0]+'.npz')
        m=load(file.with_suffix('.json'));assert m['command']==line and sha(file)==m['features']
        with np.load(file,allow_pickle=False) as z:
            mask=z['has'][:,:2].all(1)
            a.append(dict(X=z['X'][mask].astype(float),Y=z['Y'][mask].astype(float),
                          uid=m['gen']*10000+np.flatnonzero(mask)))
    assert len(a)==4
    return {k:np.concatenate([v[k] for v in a])[:16000] for k in a[0]}
def run_one(i,cut,sc,tab,nom,target,scale,directions):
    global params,sigs
    arch=cut==0
    key={'R1':cases[0],'R2':cases[1],'R4':cases[3]}.get(sc)
    if tab==5:
        seed=(10000+137*i if arch else 30000+173*i)+sum(map(ord,key))%997
    else:seed=55000+211*i if tab==7 else 88000+137*i+sum(map(ord,'W_2D_smooth'))%991
    rng=np.random.default_rng(seed)
    ix=rng.permutation(len(nom['X']))[:32000]
    if tab==7:rng.permutation(16000);rng.permutation(15999)
    j=rng.permutation(len(target['X']))[:12000]
    u=nom['uid'][ix];v=target['uid'][j]
    assert len(np.unique(u))==32000 and len(np.unique(v))==12000
    if not arch:assert not np.intersect1d(u,v).size
    sigs=target.get('is_replacement',np.zeros(len(target['X']),bool))[j]
    if sc not in ('R1','R2'):assert 0<int(sigs.sum())<len(j)
    if arch and tab==5:
        r=base_mass[i,'k2']
        assert (digest(u),digest(v))==(r['mc_order'],r['target_order'])
    elif arch:
        r=base_w[tab,i]
        # The older S10 receipt hashes the full fixed pool before permuting it.
        assert digest(u[:16000])==r['mc'] and digest(v if tab==7 else target['uid'])==r['target']
        assert int(sigs.sum())==int(r['sample_replaced'])
    else:
        r=bmass[i,cut,sc] if tab==5 else bw[i,cut,sc,tab]
        assert (digest(u),digest(v))==(r['mc'],r['target'])
        assert all(a==r[k] for k,a in folds(u,v).items())
        if tab!=5:
            assert int(sigs.sum())==int(r['n_replaced']) and digest(scale,'<f8')==r['sd_hash']
    alpha=.05 if arch or tab==5 else .04
    train_scale=np.maximum(nom['Y1'][ix[:4000]].std(0,ddof=1),1.e-6)
    rec=[]
    for flag,sd in [('as_released',scale),('train_4000',train_scale)]:
        R.setup(nom,sd)
        params=dict(trial=i,cut=cut,scenario=sc,table=tab,scale=flag,alpha=alpha,
            seed=seed,mc=digest(u[:16000] if tab==7 else u),q=digest(v),
            q_tr=digest(v[:3000]),q_ce=digest(v[3000:]),scale_hash=digest(sd,'<f8'),
            training_design=digest(u[:4000]),sig_tr=int(sigs[:3000].sum()),sig_ce=int(sigs[3000:].sum()),
            label_sha=digest(sigs,'i1'),unit='GeV' if tab==5 else 'pp')
        SEEN.clear()
        if tab==5:
            R.v._G['Y_obs_pools']={key:target['Y']}
            cfg=dict(B=.465 if sc=='R4' else .376,eps1=0.,eps2=0.,alpha_pw=.05)
            fn=R.v._step1051 if arch else R.v._run_paired_width_trial
            _,tmp=observe(fn,((key,i,cfg),),['idx32','idxQ','c1','c2','br1','br2'])
            assert np.array_equal(tmp['idx32'],ix) and np.array_equal(tmp['idxQ'],j)
            if arch and flag=='as_released':
                for k in ('1','2'):assert digest(tmp['br'+k]['w'],'<f8')==base_fits['mass_k'+k,i]['coefficient_sha']
        else:
            with augment(tab) as extra:
                l,h,ix2,j2,z,_=R.execute(tab,i,target)
            assert len(extra)==1 and np.array_equal(ix,ix2) and np.array_equal(j,j2) and z==seed
        assert len(SEEN)==(4 if tab==5 else 2),(params,len(SEEN))
        directions.extend(SEEN)
        for arm in (['k1','k2'] if tab==5 else ['k2']):
            b={k['side']:k for k in SEEN if k['arm']==arm}
            assert set(b)=={'lower','upper'}
            mult=160 if tab==5 else 100
            def vals(name):
                x=max(0,-b['lower'][name])*mult;y=min(1,b['upper'][name])*mult
                assert np.isfinite([x,y]).all() and x<=y
                return x,y
            pl,ph=vals('old_raw');wl,wh=vals('value')
            if arch:
                a=base_fits['mass_'+arm if tab==5 else 'S'+str(tab),i]
                cl,ch=[float(a['replay_'+s])*(1 if tab==5 else 100) for s in ['lower','upper']]
                h_lo,h_hi=[float(a['old_'+s])*(1 if tab==5 else 100) for s in ['lower','upper']]
            elif tab==5:
                cl,ch=[float(r[k+'_'+arm]) for k in ['lo','hi']]
                h_lo,h_hi=cl,ch
            else:
                cl,ch=[float(r[s+'04'])*100 for s in ['lower','upper']]
                h_lo,h_hi=cl,ch
            if flag=='as_released':assert max(abs(pl-cl),abs(ph-ch))<2e-7,(params,pl,cl,ph,ch)
            truth=float(r['truth'])*(1 if tab==5 else 100)
            if tab==5:
                reflo=refhi=truth
            elif arch:
                reflo=refhi=100*float(r['ref'])
            else:
                reflo,refhi=[100*float(refs[cut,tab][h]) for h in ['lo','hi']]
                assert int(cl>refhi or ch<reflo)==int(r['pool_joint_exclude'])
            stat=dict(**params,arm=arm,truth=truth,reflo=reflo,refhi=refhi,
                historical_lo=h_lo,historical_hi=h_hi,base_lo=cl,base_hi=ch,
                plain_lo=pl,plain_hi=ph,weighted_lo=wl,weighted_hi=wh,
                largest_move=max(abs(pl-wl),abs(ph-wh)),
                capped=b['lower']['capped']+b['upper']['capped'])
            for lab,(lo,hi) in dict(base=(cl,ch),plain=(pl,ph),weighted=(wl,wh)).items():
                stat[lab+'_width']=hi-lo;stat[lab+'_margin']=lo-refhi
                stat[lab+'_exclude']=int(lo>refhi or hi<reflo)
                stat[lab+'_hit']=int(lo<=truth<=hi)
            rec.append(stat)
    return rec
def archived(i,d):
    nom,a=inputs();nom['uid']=np.arange(len(nom['X']))
    sd=np.maximum(nom['Y1'].std(0,ddof=1),1.e-6)
    b=a[0];w=zero_w(a[3]);tr=R.mixture(b,w,7)
    ans=run_one(i,0,'R4',5,nom,tr,sd,d)
    w['uid']=np.arange(len(w['X']))+100000
    for t in [7,10]:ans+=run_one(i,0,'R4',t,nom,R.mixture(b,w,t),sd,d)
    return ans
def fresh_cases(i,d):
    a,notes,kin=load_all(i)
    res=[]
    for cut in [180,210]:
        mc=a[cut,'sim'];n=R.select(mc,slice(2000,None))
        scale=np.maximum(mc['Y1'][:2000].std(0,ddof=1),1.e-6)
        b=a[cut,'bg']
        res+=run_one(i,cut,'R1',5,n,b,scale,d)
        if cut==180:res+=run_one(i,cut,'R2',5,n,r2_data(i),scale,d)
        for t in (7,10):
            for sc,tar in [('ZW180',R.mixture(b,a[180,'zw'],t)),('ZW210',R.mixture(b,a[210,'zw'],t)),('sameBG',null(b,t))]+([('hardBG',R.mixture(b,zero_w(a[210,'bg']),t))] if cut==180 else []):
                if t==7 and sc=='ZW'+str(cut):res+=run_one(i,cut,'R4',5,n,tar,scale,d)
                res+=run_one(i,cut,sc,t,n,tar,scale,d)
    return res
def main(smoke=False):
    configure()
    key=hashlib.sha256(''.join(sha(k) for k in [__file__,repo/'src/stratified_betting.py',code/'fresh_runs.py',code/'run2_methods.py',code/'lab.py',src/'mass_intervals.csv',src/'W_trials.csv',out/'03/bridge/fit.csv']).encode()).hexdigest()
    rows=[];sides=[];start=time.time()
    for i in range(1 if smoke else 20):
        path=root/'compute/second_quota'/key[:12]/f'b{i:02d}.json'
        if path.exists():
            x=load(path);assert x['hash']==key
        else:
            d=[];a=archived(i,d)
            print(i,'R4 archived',len(a),flush=True)
            a+=fresh_cases(i,d)
            assert len(a)==56 and len(d)==112
            x=dict(hash=key,endpoints=a,sides=d)
            if not smoke:emit(path,x)
        rows+=x['endpoints'];sides+=x['sides']
        print(i,len(rows),len(sides),round(time.time()-start,2),flush=True)
    if not smoke:
        table(dst/'quota_trials.csv',rows);table(dst/'quota_scores.csv',sides)
if __name__=='__main__':
    with threadpool_limits(1):main('--smoke' in sys.argv)
