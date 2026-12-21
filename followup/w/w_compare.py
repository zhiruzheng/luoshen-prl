"""Matched W comparison on the public release algorithms. Requires event arrays.
Paths and trial definitions are in README.md. This script never edits original inputs.
"""
import argparse, os, sys, time, inspect, hashlib, csv, json, math
from pathlib import Path
for env in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[env]='1'
import numpy as np
from threadpoolctl import threadpool_limits
here=Path(__file__).resolve().parent
root=Path(os.environ.get("LS_SHIP",here.parents[1]))
ev=root/'verification/evidence'
sys.path[:0]=[str(root/'src'),str(root/'experiments'),str(root/'verification/manuscript/src')]
import inpac_certifier_core as core
import run_inpac_v3_final_audit as v
import run_inpac_step1_autopsy_and_obs_k2 as ten
from run_inpac_final_closures import predictable_betting_ucb as ucb
from stratified_betting import fixed_endpoint,fixed_weights
B=.376
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def put(f,data):
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open('w',encoding='utf8',newline='') as s:
        w=csv.DictWriter(s,list(data[0]),lineterminator='\n')
        w.writeheader(); w.writerows(data)
def hsh(x):return hashlib.sha256(x).hexdigest()
def sig(x,kind='<i8'):return hsh(np.ascontiguousarray(x,dtype=kind).tobytes())
def score(x,t):
    return v.eval_excl_funcs(x)['W_2D_mSD_smooth'] if t==7 else ten.eval_obs(x,'W_2D_smooth')[0]
def near(a,b,tol=1e-9):
    if abs(a-b)>tol or not np.isfinite(a+b):raise ValueError((a,b,tol))
records={(int(q['trial']),int(q['cut']),int(q['table']),q['scenario']):q for q in rows(ev/'08/quota_trials.csv') if q['scale']=='as_released' and q['table'] in ['7','10'] and q['cut']!='0'}
ref={(int(r['cut']),int(r['tab'])):r for r in rows(ev/'03/blocks/references.csv')}
oldshards={r['name']:r for r in rows(ev/'03/blocks/shards.csv')}
def load_shards(folder,prefix,source):
    names=[s for s in source if s.startswith(prefix)]
    if not names:raise RuntimeError(prefix)
    xx=[]
    for nm in names:
        meta=json.loads((folder/(nm+'.json')).read_bytes())
        fn=folder/(nm+'.npz')
        assert meta['features']==hsh(fn.read_bytes())
        assert meta['command']==source[nm]['command']
        assert float(meta['version'])==8.31 and tuple(map(float,meta['actual_cut'][1:]))==(66.,116.)
        if 'features' in source[nm]:assert meta['features']==source[nm]['features']
        with np.load(fn,allow_pickle=False) as zz:
            valid=zz['has'][:,:2].all(1)
            if 'has2' in zz:valid&=zz['has2']
            assert valid.sum()==meta['kept']
            item={k:zz[k][valid].astype('f8') for k in ('X','Y','Y2') if k in zz}
        item['uid']=meta['gen']*10000+np.flatnonzero(valid)
        xx.append(item)
    return {k:np.concatenate([a[k] for a in xx]) for k in xx[0]}
def old(i,c,tag):
    z=load_shards(cfg.nominal,f'r{i:02d}_{c}_{tag}_',oldshards)
    if tag=='bg':z=sub(z,slice(16000))
    return z
def sub(z,ix):return {k:v[ix] for k,v in z.items()}
def jobs(kind):return {l.split()[0]:dict(command=l) for l in (here/(kind+'.jobs')).read_text().splitlines()}
def mix(bg,zw,tab):
    rng=np.random.default_rng(20261216 if tab==7 else 777)
    if tab==7:
        i=rng.permutation(len(bg['X']))[:13600];m=2400
    else:i=rng.choice(len(bg['X']),10200,replace=False);m=1800
    if zw is None:zw=sub(bg,np.setdiff1d(np.arange(len(bg['X'])),i))
    j=rng.permutation(len(zw['X']))[:m] if tab==7 else rng.choice(len(zw['X']),m,replace=False)
    ix=rng.permutation(16000) if tab==7 else np.arange(12000)
    return {**{k:np.concatenate([bg[k][i],zw[k][j]])[ix] for k in ['X','Y','uid']},'labels':ix>=len(i)}
def independent(i,cut,signal):
    prefix=f'p{i:02d}_{cut}_'
    def group(name):return load_shards(cfg.new/'prospective',prefix+name+'_',jobs('power'))
    if signal:
        a,b=group('back'),group('sig')
        q={k:np.concatenate([a[k][:10200],b[k][:1800]]) for k in a}
    else:q=sub(group('null'),slice(12000))
    assert len(q['uid'])==12000
    q['labels']=np.arange(12000)>=10200
    gen=np.random.default_rng(76100000+cut*1000+i)
    j=np.r_[gen.permutation(np.r_[0:2550,10200:10650]),gen.permutation(np.r_[2550:10200,10650:12000])]
    return sub(q,j)
def index(n,i,t):
    seed=55000+211*i if t==7 else 88000+137*i+sum(map(ord,'W_2D_smooth'))%991
    gen=np.random.default_rng(seed)
    sim=gen.permutation(n)[:32000]
    if t==7:gen.permutation(16000);gen.permutation(15999)
    return sim,gen.permutation(16000 if t==7 else 12000)[:12000],seed

def certifier(fn):
    # Extract the frozen scores before the final clipping. Original driver remains immutable.
    src=inspect.getsource(fn);anchor='            endpoints[sname] = float(U_raw)'
    assert src.count(anchor)==1
    env=dict(fn.__globals__)
    src=src.replace(anchor,'            capture(locals())\n'+anchor)
    exec(src,env)
    def call(weights,*args,alpha=.04):
        details={}
        def capture(x):
            assert x['det_c']==0 and x['nQ']==9000 and x['prior'] in ('chi2_nonneg','chi2_zeroslack')
            const=x['B']**2/(4*x['a']) if x['prior']=='chi2_zeroslack' else x['t']+.5*x['eta']*(1+x['B_eff2'])
            kw=dict(D=x['D'],c_s=x['c_S'],c_q=x['c_Q'],cap_s=x['M_S'],cap_q=x['M_Gs'],constant=const,delta=x['delta'])
            def calc(w):return fixed_endpoint(x['S_ce'],x['G_obs_ce'],weights=w,**kw)
            plain=calc(np.full(9000,1/9000))
            near(plain['value'],x['U_raw'],1e-10)
            new=calc(weights)
            details[x['sname']]=dict(plain=x['U_raw'],**new)
        env['capture']=capture
        raw=env[fn.__name__](*args,alphas=(alpha,),h_bounds=(0.,1.))[alpha]
        assert set(details)=={'upper','lower'}
        lo,hi=max(0.,-details['lower']['value']),min(1.,details['upper']['value'])
        if lo>hi:raise ArithmeticError("empty interval")
        return (lo,hi,raw['lo'],raw['hi'],details)
    return call
paired=certifier(core.certify_unified_k2)
single=certifier(core.certify_archival_s1_coupled)
def analyze(t,sim,target,sd,extra_mode=False):
    x,y,z=sim['X'],sim['Y'],sim['Y2']
    q=target['Y'];lab=target['labels'][3000:]
    assert x.shape==y.shape==z.shape==(32000,6) and q.shape==(12000,6)
    weights=fixed_weights(lab,.15)
    h=score(x,t)
    F=core.C2FlatAdditiveSpline
    f=F.create(y[:4000],sd_y=sd,**({'n_inner_per_dim':(14,5,8,8,6,4)} if t==7 else {}))
    if t==7:
        def features(u):return np.hstack((f.design_mats(u,False)[0],v.tensor_2d_feats(u)))
        Q=features(q[:3000]);QC=features(q[3000:])
        size=f.design_mats(y[:1],False)[0].shape[1]
        def tensor(k):
            n=8000//k;m=24000//k;nf=int(.65*n)
            U=features(y[:n]);V=features(z[:n]) if k==2 else U
            gram=.5*(U[:nf].T@V[:nf]+V[:nf].T@U[:nf])/nf
            ev,ec=np.linalg.eigh(gram)
            gram=(ec*np.maximum(ev,0.))@ec.T
            rhs=.5*(U[:nf].T@h[:nf]+V[:nf].T@h[:nf])/nf
            best=np.inf
            for lam in (1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1):
                w=np.linalg.solve(gram+lam*np.eye(len(gram)),rhs)
                a,b=U[nf:]@w,V[nf:]@w
                r,s=h[nf:n]-a,h[nf:n]-b
                sd_r=np.sqrt(max(0.,np.mean((r-r.mean())*(s-s.mean()))))
                g=Q@w;spread=max(a.max(),g.max())-min(a.min(),g.min())
                obj=B*sd_r+2.5*np.sqrt(np.var(g)/9000.+np.var(r)/m)+.002*spread
                if obj<best:best=obj;coef=w;pen=lam
            rng=f.exact_bounds(coef[:size])[0];tail=coef[size:]
            support=(rng[0]+float(np.minimum(tail,0.).sum()),rng[1]+float(np.maximum(tail,0.).sum()))
            return U@coef,features(y[n:n+m])@coef,V@coef,features(z[n:n+m])@coef if k==2 else None,Q@coef,QC@coef,(support,0.,0.,B,0.,0.,'zero'),sig(coef,'<f8'),pen
        two=tensor(2);one=tensor(1);prior='chi2_nonneg'
    else:
        a,b,c=f.design_mats(y[:4000],True)
        u=f.design_mats(z[:4000],False)[0]
        qt,qt1,_=f.design_mats(q[:3000],True)
        qc=f.design_mats(q[3000:],False)[0]
        g=f.precompute_training_gram_k2(a,u,b,c)
        b2=f.fit_paired_bridge(h[:4000],a,u,qt,qt1,g,B=B,eps1=0.,eps2=0.,transport_mode='auto',m_cert=12000,nQ_cert=9000,alpha=.05)
        def vals(b):return b['g_range'],b['L_g'],b['beta_g'],B,0.,0.,b['mode']
        w=b2['w']
        two=a@w,f.design_mats(y[4000:16000],False)[0]@w,u@w,f.design_mats(z[4000:16000],False)[0]@w,qt@w,qc@w,vals(b2),sig(w,'<f8'),''
        a,b,c=f.design_mats(y[:8000],True)
        gram=f.precompute_training_gram_k1(a,b,c)
        b1=f.fit_s1_bridge(h[:8000],a,qt,qt1,gram,B=B,eps1=0.,eps2=0.,transport_mode='auto',m_cert=24000,nQ_cert=9000,alpha=.05)
        w=b1['w'];one=a@w,f.design_mats(y[8000:],False)[0]@w,None,None,qt@w,qc@w,vals(b1),sig(w,'<f8'),''
        prior='chi2_zeroslack'
    zeros=np.zeros(9000);zerot=np.zeros(3000)
    a,b,c,d,gt,gc,settings,key2,pen2=two
    p=paired(weights,prior,x[4000:16000],h[4000:16000],b,d,gc,zeros,x[:4000],h[:4000],a,c,gt,zerot,*settings,alpha=.05 if extra_mode else .04)
    if extra_mode:return p
    a,b,_,_,gt,gc,settings,key,pen=one
    s=single(weights,prior,h[8000:],b,gc,zeros,h[:8000],a,gt,zerot,*settings)
    residual=h[8000:]-b
    cen=residual.mean()+weights@gc
    obsvar=sum(pr**2*np.var(gc[lab==flag],ddof=1)/sum(lab==flag) for flag,pr in [(True,.15),(False,.85)])
    se=math.sqrt(np.var(residual,ddof=1)/24000+obsvar)
    bias=B*np.std(residual,ddof=1)
    hw=ten.ak_cv(bias/se,.04)*se
    fl=(max(0.,cen-hw),min(1.,cen+hw),'','',dict(flci=dict(center=cen,se=se,bias=bias,halfwidth=hw)))
    return [('k2',p,key2,pen2),('k1',s,key,pen),('split_flci',fl,key,pen)]

def evaluate(mode,i,c,t,signal,mc,scale,target):
    sim_ix,q_ix,seed=index(len(mc['X']),i,t)
    sim=sub(mc,sim_ix);q=sub(target,q_ix) if mode=='matched' else target
    u=sim['uid'];z=q['uid'];L=q['labels']
    assert len(np.unique(u))==32000 and len(np.unique(z))==12000 and not np.intersect1d(u,z).size
    oldrow=records[i,c,t,('ZW'+str(c)) if signal else 'sameBG']
    common=dict(study=mode,trial=i,cut=c,score=t,hypothesis='injected' if signal else 'null',
        sim_seed=seed,arm_calls=32000,scale_calls=2000,obs_n=len(z),B=B,alpha=.04,
        scale_hash=sig(scale,'<f8'),mc=sig(u[:16000] if t==7 else u),q=sig(z),q_tr=sig(z[:3000]),q_ce=sig(z[3000:]),
        label_sha=sig(L,'i1'),second_tr=int(L[:3000].sum()),second_ce=int(L[3000:].sum()))
    for name in ['scale_hash','mc']+(['q','q_tr','q_ce','label_sha'] if mode=='matched' else []):
        assert common[name]==oldrow[name],(name,t,i,common[name],oldrow[name])
    if mode=='power':assert common['second_tr']==450 and common['second_ce']==1350
    r=ref[c,t];r0,rl,rh=map(float,[r['pooled'],r['lo'],r['hi']])
    assert abs(rl*100-float(oldrow['reflo']))<1e-9 and abs(rh*100-float(oldrow['refhi']))<1e-9
    common.update(ref_n=int(r['n']),ref_sha=r['ref_hash'],ref=r0,reflo=rl,refhi=rh)
    res=[];sides=[]
    for method,(lo,hi,plain_l,plain_h,details),coef,pen in analyze(t,sim,q,scale):
        m=16000 if method=='k2' else 32000
        ids=dict(study=mode,trial=i,cut=c,score=t,hypothesis=common['hypothesis'],method=method)
        for side,aux in details.items():sides.append(dict(**ids,side=side,**aux))
        row=dict(**common,method=method,nt=m,sim_train=sig(u[:m//4]),sim_eval=sig(u[m//4:m]),coef=coef,ridge=pen,
            plain_lo=plain_l,plain_hi=plain_h,lo=lo,hi=hi,width=hi-lo,joint_width=hi-lo+rh-rl,
            margin=lo-rh,upper_gap=hi-rl,up=int(lo>rh),down=int(hi<rl),excluded=int(lo>rh or hi<rl))
        assert 0<=lo<=hi<=1
        if mode=='matched' and method=='k2':
            for k,j in [('lo','weighted_lo'),('hi','weighted_hi'),('plain_lo','plain_lo'),('plain_hi','plain_hi')]:
                near(row[k],float(oldrow[j])/100,2e-9)
            assert row['excluded']==int(oldrow['weighted_exclude'])
        res.append(row)
    return res,sides
def do_block(mode,i,c):
    folder=cfg.out/'blocks';fp=folder/f'{mode}_{c}_{i:02d}.json'
    if fp.exists():
        rec=json.loads(fp.read_bytes());assert rec['program']==hsh(here.joinpath('w_compare.py').read_bytes())
        return rec
    start=time.monotonic()
    raw=old(i,c,'sim')
    assert len(raw['uid'])>=34000
    scale=np.maximum(raw['Y'][:2000].std(0,ddof=1),1.e-6)
    nom=sub(raw,slice(2000,None))
    rr=[];ss=[]
    for signal in (False,True):
        if mode=='power':target=independent(i,c,signal)
        for t in (7,10):
            if mode=='matched':target=mix(old(i,c,'bg'),old(i,c,'zw') if signal else None,t)
            r,s=evaluate(mode,i,c,t,signal,nom,scale,target)
            rr+=r;ss+=s
    assert len(rr)==12 and len(ss)==20
    rec=dict(program=hsh((here/'w_compare.py').read_bytes()),rows=rr,sides=ss)
    folder.mkdir(parents=True,exist_ok=True)
    temp=fp.with_suffix('.tmp')
    temp.write_text(json.dumps(rec,allow_nan=False),encoding='utf8')
    temp.replace(fp)
    print(mode,i,c,'%.1fs'%(time.monotonic()-start),flush=True)
    return rec
def groupwrite(path,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    put(path,[{k:r.get(k,'') for k in keys} for r in rs])
def references():
    out=[]
    for c in (180,210):
        batches=[old(i,c,'ref') for i in range(20)]
        ids=np.concatenate([q['uid'] for q in batches])
        x=np.vstack([q['X'] for q in batches])
        for t in (7,10):
            r=ref[c,t];v0=score(x,t);seed=int(r['seed'])
            assert len(set(ids))==len(ids)==int(r['n']) and sig(ids)==r['ref_hash']
            for a,b in [(v0.mean(),r['pooled']),(1-ucb(1-v0,1.,.005,seed),r['lo']),(ucb(v0,1.,.005,seed),r['hi'])]:near(a,float(b))
            out.append(r)
    put(cfg.out/'references.csv',out)
def extra():
    # Use the archived pools and a separate regenerated-pool control.
    w=load_shards(cfg.new/'extra','extra',jobs('extra'))
    assert len(w['uid'])==6000
    def load(path):
        with np.load(path,allow_pickle=False) as f:return {k:f[k].astype(float) for k in ('X','Y','Y1','Y2') if k in f}
    def get(sim,bg):
        sim['Y']=sim.get('Y1',sim.get('Y'))
        sim['uid']=np.arange(len(sim['X']));bg['uid']=100000+np.arange(len(bg['X']))
        return sim,bg
    p=cfg.old/'server/prod_data'
    n,b=get(load(p/'nom_monash_k2.npz'),load(p/'obs_closure_monash.npz'))
    orig={t:float(score(np.vstack([n['X'],b['X']]) if t==7 else b['X'],t).mean()) for t in (7,10)}
    for t in orig:near(orig[t],float(ref[180,t]['historical']))
    alt=cfg.old/'pool'
    u,g=get(load(alt/'nom.npz'),load(alt/'r1.npz'))
    rs=[]
    for label,mc,bg in [('archived',n,b),('regenerated',u,g)]:
        for t in (7,10):
            target=mix(bg,w,t)
            sd=np.maximum(mc['Y'].std(0,ddof=1),1.e-6)
            for i in range(20):
                mx,qx,seed=index(len(mc['X']),i,t)
                sim=sub(mc,mx);obs=sub(target,qx)
                vals=analyze(t,sim,obs,sd,extra_mode=True)
                l,h=vals[2:4]
                rs.append(dict(pool=label,score=t,trial=i,seed=seed,mixture_seed=20261216 if t==7 else 777,ref=orig[t],
                           lo=l,hi=h,width=h-l,margin=l-orig[t],excluded=int(l>orig[t] or h<orig[t]),n_zw=int(obs['labels'].sum()),
                           q=sig(obs['uid']),sim=sig(sim['uid'][:16000]),signal=sig(w['uid'])))
            print(label,t,sum(z['excluded'] for z in rs[-20:]),np.mean([z['margin'] for z in rs[-20:]]),flush=True)
    put(cfg.out/'extra.csv',rs)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['matched','power','extra','references'])
    ap.add_argument('--nominal',type=Path);ap.add_argument('--new',type=Path,default=here/'private')
    ap.add_argument('--old',type=Path);ap.add_argument('--out',type=Path,default=here/'results')
    ap.add_argument('--first',type=int,default=0);ap.add_argument('--stop',type=int,default=20)
    ap.add_argument('--cuts',type=int,nargs='+',default=[180,210])
    cfg=ap.parse_args()
    with threadpool_limits(limits=1):
        if cfg.mode=='extra':extra()
        elif cfg.mode=='references':references()
        else:
            items=[do_block(cfg.mode,i,c) for i in range(cfg.first,cfg.stop) for c in cfg.cuts]
            if len(items)==40:
                for kind in ('rows','sides'):groupwrite(cfg.out/(cfg.mode+'_'+kind+'.csv'),[s for x in items for s in x[kind]])
