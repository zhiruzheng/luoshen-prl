"""Deterministic regression tests. No detector data required."""
import itertools
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for part in ("src","experiments","scripts","simulation/run2_cms"):
    if str(ROOT/part) not in sys.path:
        sys.path.insert(0,str(ROOT/part))
import inpac_certifier_core as core
import luoshen_checks as checks
import run_inpac_v9_geant4_closure as v9
import run_inpac_v10_selective_pu as v10
import run_hllhc_analysis as hl
import audit_evidence
from merge_prod_data import load_checked
from synthetic_integration import synthetic_pool


class Protocol(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8192)
        self.obs = np.array([.25,.5])
        self.args = dict(prior="chi2_zeroslack",g_range=(0.,1.),L_g=2.,beta_g=0.,
                         B=.376, eps1=0.,eps2=0., transport_mode="zero")
        for k,n in (("_tr",100),("_cert",500)):
            x = rng.uniform(.2,.8,size=(n,6))
            self.args["X"+k]=x
            self.args["h"+k]=x[:,0]
            for key in ("gY1","gY2"):
                self.args[key+k]=x[:,0]+rng.uniform(-.09,.09,size=n)
            self.args["gY_obs"+k]=rng.uniform(.2,.8,n)
            self.args["gsq_obs"+k]=np.zeros(n)

    def certify(self,**kw):
        return core.certify_unified_k2(**dict(self.args,**kw))[.05]

    def test_identical_replica_same_rows_is_single(self):
        for exact in (False, True):
            kw=self.args.copy()
            for suffix in ("_tr","_cert"):
                if exact:
                    kw["gY1"+suffix]=kw["h"+suffix].copy()
                kw["gY2"+suffix]=kw["gY1"+suffix].copy()
            single={k.replace("gY1","gY"):v for k,v in kw.items()
                    if not k.startswith(("X","gY2"))}
            p=core.certify_unified_k2(**kw)[.05]
            s=core.certify_archival_s1_coupled(**single)[.05]
            for k in ("lo","hi","width"):
                self.assertAlmostEqual(p[k],s[k],places=13)

    def test_w1_penalty_both_endpoints(self):
        o=self.obs
        self.assertAlmostEqual(core._build_obs_score(o,0*o,(0,1),2.,0.,1.,.1,0.,"w1",0.)[2],.2)
        base = self.certify()
        shift = self.certify(eps1=.1,transport_mode="w1")
        self.assertAlmostEqual(base["lo"]-shift["lo"],.2)
        self.assertAlmostEqual(shift["hi"]-base["hi"],.2)

    def test_s1_w1(self):
        kw={k.replace("gY1","gY"):v for k,v in self.args.items()
            if not k.startswith(("X","gY2"))}
        b=core.certify_archival_s1_coupled(**kw)[.05]
        kw.update(transport_mode="w1",eps1=.1)
        a=core.certify_archival_s1_coupled(**kw)[.05]
        self.assertAlmostEqual(a["width"]-b["width"],.4)

    def test_invalid_mode(self):
        for k,e1,e2 in (("typo",0,0),("zero",.01,0),("w1",0,.1),("w2",.01,0)):
            with self.assertRaises(ValueError):
                self.certify(transport_mode=k,eps1=e1,eps2=e2)
        self.assertEqual(core._resolve_transport("auto",0,.001,True),"w2")
        self.assertEqual(core._resolve_transport("auto",.001,0,True),"w1")

    def test_invalid_input(self):
        for k,x in (("B",-1.),("B",np.nan),("eps1",-1),("alphas",(0.,)),
                    ("alphas",()),("alphas",(.05,.05)),("g_range",(.9,.2)),
                    ("h_cert",np.full(500,2.)),("gY1_tr",np.ones((100,1))),
                    ("gY1_cert",np.ones(499)),("gY2_cert",np.full(500,np.nan)),
                    ("gY_obs_cert",np.full(500,np.inf)),("gsq_obs_tr",-np.ones(100)),
                    ("prior","kl")):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.certify(**{k:x})

    def test_empty_not_counted_as_win(self):
        for u in (-.7,math.nan):
            with self.assertRaises(ArithmeticError):
                core._checked_interval(dict(lower=.1,upper=u),0,1)

    def test_support_frozen(self):
        with self.assertRaises(ValueError):
            self.certify(prior="chi2_nonneg",h_levels=(0.,1.))
        for prior in ("chi2_nonneg","huber","kl"):
            r=self.certify(prior=prior,B_kl=.15,w_hi=2.)
            self.assertTrue(0 <= r["lo"] <= r["hi"] <= 1)

    def test_exchangeable_k2(self):
        flip = {f"gY{i}_{s}":self.args[f"gY{3-i}_{s}"] for i in (1,2) for s in ("tr","cert")}
        for prior in ("chi2_nonneg","chi2_zeroslack","kl"):
            a=self.certify(prior=prior,B_kl=.1)
            b=self.certify(prior=prior,B_kl=.1,**flip)
            self.assertAlmostEqual(a["lo"],b["lo"])
            self.assertAlmostEqual(a["hi"],b["hi"])

    def test_spline_and_absorbing_state(self):
        np.testing.assert_equal(core._hat_1d(np.ones(4),np.ones(1)),np.ones((4,1)))
        x=np.ones((50,6))
        x[:,1]=np.arange(50)%2
        fam=core.C2FlatAdditiveSpline.create(x)
        mask=np.arange(50)%3==0
        a,d,e=v9.absorbing_design_mats(fam,x,mask,True)
        for arr in [a]+d+e:
            self.assertTrue((arr[~mask]==0).all())
        self.assertTrue(np.allclose(a[mask].sum(axis=1),6.))

    def test_spline_envelope(self):
        rng=np.random.default_rng(42)
        f=core.C2FlatAdditiveSpline.create(rng.normal(size=(500,6)))
        a,d,e=f.design_mats(rng.uniform(-4,4,(3000,6)))
        for _ in range(5):
            w=rng.normal(size=f.total_dim)
            y,g2=f.eval_val_and_grad_sq(a,d,w)
            (l,h),L,beta=f.exact_bounds(w)
            self.assertTrue(y.min()>=l-1e-10 and y.max()<=h+1e-10 and g2.max()<=L**2+1e-9)
            for off,n,hess in zip(f.offsets,f.n_red,e):
                self.assertLessEqual(np.max(np.abs(hess@w[off:off+n])),beta+1e-9)

    def test_tangent_majorants(self):
        v=np.linspace(-2,2,75)[:,None]
        z=np.linspace(-2,2,133)[None,:]
        for eta in (.1,.43,1.):
            for hi in (1.7,np.inf):
                L=core.huber_exact_local_curvature(v,-2.,2.,eta,0.,hi)
                q=core.huber_phi(v,eta,0.,hi)+core.huber_dphi(v,eta,0.,hi)*(z-v)+.5*L*(z-v)**2
                self.assertTrue((q+1e-10>=core.huber_phi(z,eta,0.,hi)).all())
            L=core.kl_exact_local_curvature(v,2.,eta)
            q=core.kl_psi(v,eta)+core.kl_dpsi(v,eta)*(z-v)+.5*L*(z-v)**2
            self.assertTrue((q+1e-9*np.maximum(1.,np.abs(q))>=core.kl_psi(z,eta)).all())

    def test_factorial_identity(self):
        # Exhaust all signs. The interaction term is counted exactly once.
        u,v,b,c = np.array(list(itertools.product((-1,1),repeat=4))).T
        def f(s,t):
            return 4.+2.*s+3.*t+.5*s*t
        x,y,z,w=f(u,b),f(u,c),f(v,b),f(v,c)
        r=v9.anova_4way_exact(x,y,z,w,n_boot=100)
        for k,e in dict(A=16, VS=4, VB=9, VSB=.25, M=29.25).items():
            self.assertAlmostEqual(r[k],e)
        self.assertAlmostEqual(np.mean(x*y),20.)
        self.assertAlmostEqual(np.mean(x*z),25.)
        self.assertAlmostEqual(np.mean(x*w),16.)
        with self.assertRaises(ValueError):
            v9.anova_4way_exact(x,y,z,w[:-1])

    def test_run2_prefix(self):
        import run_inpac_final_closures as r
        x=np.random.default_rng(20).normal(size=(34025,6))
        d={"X":x,"Y1":2*x}
        c={"X":x[:25],"Y1":2*x[:25]}
        sd, used=r.split_calibration(d,c)
        self.assertEqual(len(x[used]),32000)
        np.testing.assert_allclose(sd,np.std(2*x[25:2025],axis=0,ddof=1))
        with self.assertRaises(ValueError):
            r.split_calibration(d,dict(c,X=x[1:26]))

    def test_same_bridge_witness(self):
        h=np.array([0.,1.,0.,1.])
        p,m=h+.5,1.5-h
        res=checks.witness_alignment(h,h*.1,h*.2,p,m,p,m)
        self.assertAlmostEqual(res["delta_h"],.5)
        self.assertAlmostEqual(res["delta_g"],.1)
        self.assertAlmostEqual(res["unresolved"],.4)
        self.assertAlmostEqual(res["swapped_unresolved"],.45)

    def test_overlap(self):
        rng=np.random.default_rng(776)
        w=rng.uniform(0,2,12000)
        train,test=checks.fold_resample(w,2-w,rng)
        self.assertEqual(len(np.intersect1d(np.concatenate(train),np.concatenate(test))),0)

    def test_exact_bernoulli_upper_tail(self):
        for n in (5,20,80):
            upper=np.array([checks.bounded_mean_ucb((np.arange(n)<k).astype(float),.05)
                            for k in range(n+1)])
            self.assertTrue((np.diff(upper)>=-1e-10).all())
            for p in np.linspace(0,1,101):
                mass=sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1) if upper[k]<p)
                self.assertLessEqual(mass,.05+1e-10)

    def test_crn_bad_mass(self):
        x=np.zeros((2000,6))
        h=np.ones(len(x),dtype=bool)
        def checked(y,hj):
            return checks.calibrate_crn(x,h,y,hj,np.ones(6),.376,1.)
        null=checked(x,h)
        self.assertGreater(null["exception_hi"],0)
        y=x.copy()
        y[:20,0]=4
        g=h.copy()
        g[20:30]=False
        alt=checked(y,g)
        self.assertEqual(alt["n_exceed"],20)
        self.assertAlmostEqual(alt["flip_rate"],.005)
        self.assertGreater(alt["exception_hi"],null["exception_hi"])
        self.assertEqual(checked(y,~h)["exception_hi"],1.)

    def test_budget(self):
        for mu in (40,140,200):
            for m,g in zip(v10.cost_budget(mu),(0,.03674)):
                h=6.8063
                c=v10.MEASURED_CB_TIMING["by_mu"][str(mu)]["cb_ms_mean"]/1000
                full=12000*(2*h+2*c+g)
                self.assertLessEqual(m*(h+2*c+g),full)
                self.assertGreater((m+1)*(h+2*c+g),full)

    def test_chunks(self):
        chs=[dict(t_start=k,t_end=k+10,n_pool=24497) for k in range(0,100,10)]
        checks.validate_chunks(chs)
        for bad in (chs[:-1],chs[1:],chs+[chs[-1]],chs[::2]):
            with self.assertRaises(ValueError):
                checks.validate_chunks(bad)
        spec=v10._all_shard_specs()
        self.assertEqual(len(set(spec)),74)
        obj=dict(idx=8,kind="b3",spec=list(spec[8]),stamp="s",
                 data=dict(det="pf",mu=40,t_start=0,t_end=10))
        checks.validate_shard(obj,8,spec[8],"s")
        for k in ("idx","kind","stamp","spec"):
            with self.assertRaises(ValueError):
                checks.validate_shard(dict(obj,**{k:"other"}),8,spec[8],"s")

    def test_paired_decisions(self):
        ch=dict(t_start=0,t_end=2)
        data=dict(w=[4,4],cov=2,excl_1s=1,excl_2s=1,paired=[
            [0,-.2,1,5,2,4],[1,1.3,3,7,2,4]])
        checks.validate_record(data,ch,True)
        for k,value in (("cov",1),("excl_1s",0),("excl_2s",2),("w",[4,np.nan]),("w",[3,4])):
            with self.assertRaises(ValueError):
                checks.validate_record(dict(data,**{k:value}),ch,True)

    def test_cache(self):
        rng=np.random.default_rng(22)
        d=dict(X=rng.normal(size=(7,6)),micro=rng.normal(size=(7,8)),n_raw=8,n_fid=7,
               row_id=np.arange(7),base_seed=np.ones(7),ev_id=np.arange(7))
        for j,mu in itertools.product("pc",(0,40,140,200)):
            for v in ("1","j"):
                key=f"{j}{mu}_{v}"
                d[key]=d["X"]
                d[key+"_has"]=np.ones(7,bool)
        checks.validate_cache(d,False,"toy",True)
        for k,x in (("row_id",np.zeros(7)),("ev_id",np.zeros(7)),
                    ("p0_1",np.zeros((8,6))),("c140_1_has",np.ones(7))):
            with self.assertRaises(ValueError):
                checks.validate_cache(dict(d,**{k:x}),False,"toy",True)
        with self.assertRaises(ValueError):
            checks.audit_pools({"a":d,"b":d})

    def test_duplicate_shard(self):
        with tempfile.TemporaryDirectory() as t:
            fn=str(Path(t)/"a.npz")
            a=np.arange(30).reshape(5,6)
            np.savez(fn,X=a,Y=a,n_raw=5,n_kept=5)
            seen=set()
            load_checked(fn,("Y",),seen)
            with self.assertRaises(ValueError):
                load_checked(fn,("Y",),seen)

    def test_summaries(self):
        out,tables=audit_evidence.audit()
        self.assertAlmostEqual(out["rank_correlations"]["r4"],.82889305816)
        self.assertEqual(out["selection"]["fixed_bridge"]["pilot"]["wins"],21)
        self.assertEqual(len(tables["archived_exclusion"]),264)
        self.assertAlmostEqual(out["figure_2b"]["all"]["rank"],.94642958748)

    def test_hl_integration(self):
        rng=np.random.default_rng(182)
        a=synthetic_pool(3200,rng,0)
        b=synthetic_pool(3200,rng,0)
        t=synthetic_pool(6000,rng,0)
        def pack(d,k):
            k="p200_"+k
            return hl._packed(d[k],d[k+"_has"])
        hl._DATA.update(mu=200,Xp=a["X"],Y1p=pack(a,"1"),Y2p=pack(a,"ind"),Yjp=pack(a,"j"),
                        X32=np.vstack([a["X"],b["X"]]),Y32=np.vstack([pack(a,"1"),pack(b,"1")]))
        for k in ("py8","hw7","zw","py8_jes"):
            hl._DATA["X_"+k]=t["X"]
            hl._DATA["Y_"+k]=pack(t,"j" if k=="py8_jes" else "1")
        r=hl._run_trial(("R5_JES_betting","mean_mass","R5_JES",0,.376,1.,.045))
        self.assertEqual(r["actual_calls"],6400)
        self.assertEqual(r["crn"]["n_cal"],400)
        self.assertTrue(0 < r["w_k2"] <= 160)


if __name__ == "__main__":
    unittest.main()
