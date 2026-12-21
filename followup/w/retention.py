"""S19 PF at 200. Within-partition hard-row resampling under the unchanged tracker."""
import sys,os,csv,json,hashlib,gzip,argparse,time
from pathlib import Path
for env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[env]='1'
import numpy as np
from threadpoolctl import threadpool_limits
def sh(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()
def resample(v,cuts,g):
    return np.concatenate([g.choice(v[a:b],b-a,replace=True) for a,b in zip(cuts[:-1],cuts[1:])])
def fit(ix,iq):
    X=x[ix];h,sc,_=m.eval_obs(X,'mean_mSD')
    yt,ht=ys[0][0][ix[:3000]],ys[0][1][ix[:3000]]
    sd=np.maximum(np.std(yt[ht],axis=0),1e-3)
    fam=m.C2FlatAdditiveSpline.create(yt[ht],sd_y=sd)
    def design(pair,ids,derivatives):
        return m.absorbing_design_mats(fam,pair[0][ids],pair[1][ids],derivatives)
    U,d,e=design(ys[0],ix[:6000],True)
    U=np.vstack((U,design(ys[0],ix[6000:],False)[0]))
    Q,Q1,_=design(obs,iq[:1500],True);Z,Z1,_=design(obs,iq[1500:],True)
    ans={}
    def cut(a,n):return [r[:n] for r in a] if isinstance(a,list) else a[:n]
    for j,arm in enumerate(('single','full','overlay')):
        n=24000 if not j else 12000;r=n//4
        T=U[:r];d1=cut(d,r);d2=cut(e,r)
        if j:
            V=design(ys[j],ix[:n],False)[0]
            gram=fam.precompute_training_gram_k2(T,V[:r],d1,d2)
            fit=fam.fit_paired_bridge;args=(h[:r],T,V[:r],Q,Q1,gram)
        else:
            gram=fam.precompute_training_gram_k1(T,d1,d2)
            fit=fam.fit_s1_bridge;args=(h[:r],T,Q,Q1,gram)
        b=fit(*args,B=.376,eps1=0.,eps2=0.,transport_mode='zero',m_cert=n-r,nQ_cert=4500,alpha=.05)
        w=b['w'];gt,st=fam.eval_val_and_grad_sq(Q,Q1,w);gc,ss=fam.eval_val_and_grad_sq(Z,Z1,w)
        support=m.safe_g_range(b['g_range'])
        if j:
            spec=(X[r:n],h[r:n],U[r:n]@w,V[r:n]@w,gc,ss,X[:r],h[:r],T@w,V[:r]@w,gt,st)
            fn=m.certify_unified_k2
        else:
            spec=(h[r:n],U[r:n]@w,gc,ss,h[:r],T@w,gt,st)
            fn=m.certify_archival_s1_coupled
        got=fn('chi2_zeroslack',*spec,support,0.,0.,.376,0.,0.,transport_mode='zero',alphas=(.05,),h_bounds=(0.,1.))[.05]
        lo,hi=max(0.,got['lo'])*sc,min(1.,got['hi'])*sc
        assert 0<=lo<=hi<=160
        ans.update({arm+'_lo':lo,arm+'_hi':hi,arm:hi-lo})
    return ans
def process(i,rep):
    rng=np.random.default_rng(420000+173*i)
    orig=rng.permutation(len(x))[:24000];data=rng.choice(len(obs[1]),size=6000,replace=False)
    seed=77100000+100*i+rep
    rng=np.random.default_rng(seed)
    ix=orig if not rep else resample(orig,[0,3000,6000,12000,24000],rng)
    iq=data if not rep else resample(data,[0,1500,6000],rng)
    assert not np.intersect1d(iq[:1500],iq[1500:]).size
    for n in [12000,24000]:assert not np.intersect1d(ix[:n//4],ix[n//4:n]).size
    ans=fit(ix,iq)
    if not rep:
        for arm,method in zip(('single','full','overlay'),('k1_24k','full_12k','pu_12k')):
            for key in ('lo','hi'):
                val=float(base[i,method][key])
                assert abs(ans[arm+'_'+key]-val)<1e-7,(arm,i,key,ans[arm+'_'+key],val)
    return dict(partition=i,replicate=rep,seed=seed if rep else 420000+173*i,mc_hash=sh(ix+2000),obs_hash=sh(iq),**ans)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('v10',type=Path);ap.add_argument('cache',type=Path);ap.add_argument('archive',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--stop',default=100,type=int)
    args=ap.parse_args()
    sys.path[:0]=[str(args.v10/'src'),str(args.v10/'experiments')]
    import run_inpac_v10_selective_pu as m
    with gzip.open(args.archive,'rt') as f:
        base={(int(r['trial']),r['method']):r for r in csv.DictReader(f) if r['mu']=='200' and r['reg']=='r1' and r['obs']=='mean_mSD' and r['det']=='pf'}
    with np.load(args.cache/'g4_py8_nom_32k.npz') as z:
        x=z['X'][2000:].astype(float)
        ys=[(z['p200_'+k][2000:].astype(float),z['p200_'+k+'_has'][2000:]) for k in ('1','ind','fhs')]
    with np.load(args.cache/'g4_py8_r1_10k.npz') as q:obs=q['p200_1'].astype(float),q['p200_1_has']
    assert len(x)==24497 and len(obs[1])==8329
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.time()
    with threadpool_limits(limits=1):
        for i in range(args.stop):
            dst=args.out/f'pf_{i:03d}.csv'
            if dst.exists():continue
            rs=[process(i,j) for j in range(6)]
            with dst.with_suffix('.part').open('w',newline='') as f:
                writer=csv.DictWriter(f,list(rs[0]),lineterminator='\n')
                writer.writeheader();writer.writerows(rs)
            dst.with_suffix('.part').replace(dst)
            print(i,round(time.time()-start,2),flush=True)
        if args.stop==100:
            lines=[(args.out/f'pf_{j:03d}.csv').read_text().splitlines() for j in range(100)]
            assert all(len(k)==7 and k[0]==lines[0][0] for k in lines)
            (args.out.parent/'baseline_resamples.csv').write_bytes(('\n'.join([lines[0][0]]+[row for k in lines for row in k[1:]])+'\n').encode())
