"""Reanalyse pre-existing Geant4 caches with a fixed 600-event bridge.
No detector calls. The comparison is exploratory. Cells share events.
Run from a separate directory. No writes to the simulator repository.
"""
import os, argparse, csv, json, hashlib, sys
from pathlib import Path
for t in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ[t+"_NUM_THREADS"] = "1"
if os.getenv("LUOSHEN_CORE_DIR"):
    raise RuntimeError("Unset LUOSHEN_CORE_DIR first.")
import numpy as np
bank={"pilot":[],"Pythia8":[],"Herwig7":[]}
from threadpoolctl import threadpool_limits

def require(flag, why):
    if not flag:
        raise ValueError(why)

def fit_design(v, data, tag, rows, fam, grad=False):
    y = data[tag][rows].astype(np.float64)
    valid = data[tag+"_has"][rows]
    require(valid.dtype==bool and len(valid)==len(y), "bad mask")
    return v.absorbing_design_mats(fam, y, valid, grad)

def predict(v, train, ref, fam, tx, y11, y22, grad, gram, key, tag, mu, obs):
    # Reproduce the original paired fit on the first 600 rows only.
    h,scale,_ = v.eval_obs(tx, obs)
    w=fam.fit_paired_bridge(h,y11,y22,y11,grad,gram,B=.376,eps1=0.,eps2=0.,
          transport_mode="zero",m_cert=10000,nQ_cert=4500,alpha=.05)["w"]
    # Pilot plug-in estimates via covariance contrasts, not the V9 ANOVA helper.
    P=slice(600,2000)
    a,b,c,d=[fit_design(v,train,tag+q,P,fam)[0] for q in
             (("1","fhs","fpu","ind") if mu else ("1","1","2","2"))]
    hp,_,_=v.eval_obs(train["X"][P].astype(float),obs)
    r,s,t,u=[(hp-z@w)*scale for z in (a,b,c,d)]
    M=np.mean((r*r+s*s+t*t+u*u)/4)
    A=np.mean((r*u+s*t)/2)
    S=np.mean((r*s+t*u)/2)-A
    B=np.mean((r*t+s*u)/2)-A
    I=M-A-S-B
    require(M>0 and np.isfinite([M,A,S,B,I]).all(), "invalid pilot")
    deviation=max(abs(x-ref[key][y])/M for x,y in zip([M,A,S,B,I],["M","A","VS","VB","VSB"]))
    require(deviation<1e-6, f"pilot mismatch {key} = {deviation}")
    m=(r*r+s*s+t*t+u*u)/4
    bv=(r*t+s*u-r*u-s*t)/2
    bi=((r-s)**2+(t-u)**2)/4
    md=(r*r+s*s)/2
    bd=(r-s)**2/2
    require(abs(np.mean(bi)-B-I)<1.e-8*M and abs(np.mean(bv)-B)<1.e-8*M,"interaction identity")
    if mu:
        bank["pilot"].append(np.column_stack((m,bv,bi,md,bd)))
    return w, dict(pilot_direct=100*bd.mean()/md.mean(),pilot_M=M,pilot_S=100*S/M,pilot_B=100*B/M,pilot_interaction=100*I/M,
                   pilot_BplusInteraction=100*(B+I)/M,pilot_v9_max_error=deviation)

def test(name, v, ds, rows, fam, tag, mu, coeffs):
    # Held-out observations require just S1B1 and S1B2, no S2 or four-way identity.
    a=fit_design(v,ds,tag+"1",rows,fam)[0]
    b=fit_design(v,ds,tag+("fhs" if mu else "1"),rows,fam)[0]
    x=ds["X"][rows].astype(float)
    for obs,(w,est) in coeffs.items():
        ht,sc,_=v.eval_obs(x,obs)
        r=(ht-a@w)*sc
        s=(ht-b@w)*sc
        m=np.mean((r*r+s*s)/2)
        require(np.isfinite(m) and m>0,"zero denominator")
        # Normalized residual-second-moment reduction in percentage points of M.
        val=100*(1-np.mean(r*s)/m)
        stable=100*np.mean((r-s)**2)/(2*m)
        require(abs(val-stable)<1e-9,"cross moment mismatch")
        # Sensitivity to a non-symmetrized estimator with the first readout only.
        alt=100*(1-np.mean(r*s)/np.mean(r*r))
        if not mu:
            require(abs(val)<1e-10 and abs(est["pilot_BplusInteraction"])<1e-10,"control failed")
        if mu:
            bank[name].append(np.column_stack(((r*r+s*s)/2,(r-s)**2/2)))
        yield dict(error_direct=abs(stable-est["pilot_direct"]),obs=obs,n_test=len(x),**est,test_M=m,test_pct=stable,test_first_only=alt,
                   error_B=abs(stable-est["pilot_B"]),
                   error_BplusInteraction=abs(stable-est["pilot_BplusInteraction"]))

def summary(rows):
    out={}
    for sample in ("Pythia8","Herwig7"):
        for subgroup in ("all_nonzero",40,140,200,0):
            f=[x for x in rows if x["test"]==sample and
               (x["mu"]>0 if subgroup=="all_nonzero" else x["mu"]==subgroup)]
            e=np.array([[x["error_B"],x["error_BplusInteraction"]] for x in f])
            alt=np.array([[abs(x["test_first_only"]-x[p]) for p in ("pilot_B","pilot_BplusInteraction")] for x in f])
            out[sample+"_"+str(subgroup)]=dict(cells=len(f),mean_absolute_error=e.mean(0).tolist(),
                   direct_mae=float(np.mean([x["error_direct"] for x in f])),
                   median_absolute_error=np.median(e,axis=0).tolist(),wins=int(sum(e[:,1]<e[:,0]-1e-10)),
                   worst_excess=float(max(e[:,1]-e[:,0])),first_readout_mae=alt.mean(0).tolist(),
                   first_readout_wins=int(sum(alt[:,1]<alt[:,0]-1e-10)))
    return out


def bootstrap(source,results,n_res=2000):
    """One common iid row resample across all 30 dependent settings per pool.
    The bridge, design and simulation libraries are fixed. Percentiles are
    descriptive only. Bootstrap the pilot separately from the test pools."""
    seed=20261219
    rng=np.random.default_rng(seed)
    def samples(X):
        n,k=X.shape
        Y=np.empty((n_res,k))
        for i in range(0,n_res,50):
            m=min(n_res-i,50)
            idx=rng.integers(n,size=(m,n))
            weights=np.array([np.bincount(ix,minlength=n) for ix in idx],dtype=float)
            Y[i:i+m]=weights@X/n
        return Y.reshape(n_res,30,-1)
    def interval(x):
        return np.quantile(x,[.025,.5,.975]).tolist()
    pilot=samples(np.hstack(source["pilot"]))
    main=100*pilot[:,:,1]/pilot[:,:,0]
    joint=100*pilot[:,:,2]/pilot[:,:,0]
    pair=100*pilot[:,:,4]/pilot[:,:,3]
    out={"resamples":n_res,"seed":seed,"quantiles":[.025,.5,.975]}
    for name in ("Pythia8","Herwig7"):
        f=[x for x in results if x["test"]==name and x["mu"]>0]
        pred=samples(np.hstack(source[name]))
        test=100*pred[:,:,1]/pred[:,:,0]
        b,j,t=[np.mean(abs(test-x),axis=1) for x in (main,joint,pair)]
        checks=np.hstack(source[name]).mean(axis=0).reshape(30,-1)
        require(np.allclose(100*checks[:,1]/checks[:,0],[x["test_pct"] for x in f]),"bad ordering")
        out[name]={"B_minus_joint":interval(b-j),"direct_pair_minus_joint":interval(t-j),
                   "B_MAE":interval(b),"joint_MAE":interval(j),"direct_pair_MAE":interval(t)}
    return out

def main(repo,out):
    for collection in bank.values(): collection.clear()
    sys.path[:0]=[str(repo/"src"),str(repo/"experiments")]
    import run_inpac_v9_geant4_closure as v
    from luoshen_checks import load_cache
    d=repo/"data"/"geant4_fullsim"/"merged_npz"
    paths=[d/"g4_py8_nom_32k.npz",d/"g4_hw7_pair_10k.npz"]
    train,hw=[load_cache(p,True) for p in paths]
    xx=np.vstack([td["X"] for td in (train,hw)])
    require((len(train["X"]),len(hw["X"]))==(26497,8081),"unexpected sample size")
    require(len(np.unique(xx,axis=0))==len(xx),"duplicate X descriptors")
    pilot=repo/"results"/"real_cpp_v9_geant4_closure.json"
    ref=json.loads(pilot.read_bytes())["part2_anova_and_pilot"]["pilot_rho_py8"]
    tx=train["X"][:600].astype(float)
    results=[]
    for view,prefix in (("PF","p"),("Calo","c")):
        for mu in (0,40,140,200):
            tag=f"{prefix}{mu}_"
            raw=train[tag+"1"][:600].astype(float)[train[tag+"1_has"][:600]]
            fam=v.C2FlatAdditiveSpline.create(raw,sd_y=np.maximum(np.std(raw,axis=0),1.e-3))
            a,ag,ah=fit_design(v,train,tag+"1",slice(600),fam,True)
            b=fit_design(v,train,tag+("ind" if mu else "2"),slice(600),fam)[0]
            gram=fam.precompute_training_gram_k2(a,b,ag,ah)
            co={}
            for obs in v.OBS_LIST:
                key=f"{view.lower()}_mu{mu}_{obs}"
                co[obs]=predict(v,train,ref,fam,tx,a,b,ag,gram,key,tag,mu,obs)
            for name,ds,sl in (("Pythia8",train,slice(2000,None)),("Herwig7",hw,slice(None))):
                results.extend(dict(test=name,view=view,mu=mu,**item) for item in test(name,v,ds,sl,fam,tag,mu,co))
    require(len(results)==80,"incomplete set")
    stats=summary(results)
    files=paths+[pilot,Path(v.__file__),repo/"src"/"inpac_certifier_core.py",repo/"src"/"luoshen_checks.py",
                 repo/"experiments"/"run_inpac_step1_autopsy_and_obs_k2.py",Path(__file__)]
    info=dict(conditional_bootstrap=bootstrap(bank,results), sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              scope="Retrospective, same stored responses. X descriptor disjointness is not a raw event or RNG audit.",
              fit="Pythia8 [0,600)",pilot="Pythia8 [600,2000)",tests=["Pythia8 [2000,26497)","Herwig7 [0,8081)"],
              errors="percentage points, columns B then B+interaction",stats=stats)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"cross_moment_cells.csv").open("x",newline="",encoding="utf8") as g:
        wr=csv.DictWriter(g,list(results[0]))
        wr.writeheader()
        wr.writerows(results)
    with (out/"cross_moment_summary.json").open("x",encoding="utf8") as g:
        json.dump(info,g,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in stats.items() if "nonzero" in k},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("--out",type=Path,default=Path("replay"))
    args=p.parse_args()
    with threadpool_limits(limits=1):
        main(args.repo.resolve(),args.out)
