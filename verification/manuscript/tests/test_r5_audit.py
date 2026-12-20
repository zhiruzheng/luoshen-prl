import os, sys, unittest
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'src', REPO / 'experiments', REPO / 'experiments' / 'r5_audit'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np
from data import calibrate_crn, B
from certificate import fit_cut,parts,block,tune,certify
from templates import score,fit,calibration,factors,design,fit_bridge,compare
import bridge,quadratic
from scipy.stats import beta
rng=np.random.default_rng(7362)

class Checks(unittest.TestCase):
    def test_conditional(self):
        for s in (-1,1):
            for _ in range(80):
                n=7
                w=rng.dirichlet(np.ones(n));h=rng.random()
                Z=s*(h-rng.uniform(0,.65,(5,n)));x=Z[0]
                r=w@x;D=Z.max(0)-x;d=w@D
                a=rng.uniform(.1,5);c=rng.uniform(-.3,.3)
                Y=x[:,None];T=x[None,:]
                for pair in (False,True):
                    y=T if pair else Y
                    S=score(Y,y,a,c)
                    C=D[:,None]*(1+2*a*(y-c)+a*D[:,None])
                    ans=w@np.broadcast_to(S+C,(n,n))@w
                    goal=r+d+a*(r+d-c)**2
                    penalty=(w@((D-d)**2))*a if pair else (w@((x+D-r-d)**2))*a
                    self.assertAlmostEqual(ans,goal+penalty,places=11)
    def test_correlated_replica_can_fail(self):
        # With the same marginal law, the second draw can be correlated with the correction.
        # x = +/-0.1; D=0.2 for x positive. y=-x is not a valid independent draw.
        x=np.array([.1,-.1]);D=np.array([.2,0.]);a=3.
        c=np.mean(D*(1+2*a*(-x)+a*D))
        self.assertLess(c,D.mean()+a*D.mean()**2)
    def test_signed_support_and_multiple_templates(self):
        for pair in (False,True):
            for s in (-1,1):
                n=2000
                h=rng.choice([0.,1.],n)
                Z=s*(h-rng.choice([0.,.65],(6,n)))
                y=Z[1] if pair else Z[0]
                cfg=fit(Z[0],y,s*.65*rng.random(n),s,.65,pair,(9000,4500,n))
                C=calibration(cfg,Z[0],y,Z[2:])
                d=np.maximum(0,Z[2:].max(0)-Z[0])
                np.testing.assert_allclose(C,d*(1+2*cfg.a*(y-cfg.c)+cfg.a*d),atol=1e-12)
                self.assertLessEqual(C.max(),cfg.maxima[2]+1e-12)
                self.assertTrue(np.isfinite(factors(cfg,C,2)).all())
                self.assertTrue(all(cfg.D*(b-u)/m<=.9400001 for b,u,m in zip(cfg.maxima,cfg.offsets,cfg.counts)))
                with self.assertRaises(ValueError):calibration(cfg,Z[0],y,Z[2:,:-1])
    def test_joint_streams_mgf(self):
        for _ in range(24):
            D=4.; bound=0.; mgf=1.
            for m in (7,11,23):
                p=rng.dirichlet(np.ones(5));v=rng.random(5);b=rng.random()
                mgf*=float(p@(1+D*(b-v)/m))**m
                bound+=p@v-b
            self.assertLessEqual(mgf*np.exp(D*bound),1+1e-12)
    def test_train_isolation(self):
        h=rng.random(12000);A=rng.random((len(h),16))
        t=slice(2000,3000)
        w=fit_bridge(h,A,t)
        h[:2000]=0;h[3000:]=1;A[:2000]=1;A[3000:]=0
        np.testing.assert_array_equal(w,fit_bridge(h,A,t))
        with self.assertRaises(ValueError):compare(h,(A,None,A[:6000],[A[:2000]]),True)
    def test_cost_exceptions(self):
        y=np.zeros((2000,6))
        z=y.copy();z[:30,0]=2;z[30:40,0]=1
        u=np.ones(len(y),bool);v=u.copy();v[50:90]=False
        r=calibrate_crn(y,u,z,v,np.ones(6),B,1.)
        p=beta.isf(.01/3,71,1930)
        self.assertEqual(r['n_exceed'],30)
        self.assertAlmostEqual(r['exception_hi'],p+B*np.sqrt(p),places=12)
        self.assertEqual(r['flip_rate'],.02)
    def test_unstructured_duals(self):
        for _ in range(35):
            v=rng.normal(size=6);b=rng.normal();M=rng.normal(size=(6,6))*.05
            M=(M+M.T)/2
            lam=1.+max(0.,np.linalg.eigvalsh(M).max())
            for module,model in ((bridge,(v,b,lam,-1.)),(quadratic,(v,b,lam,-1.,M))):
                y=rng.normal(size=(100,6));x=y+rng.normal(size=y.shape)*rng.uniform(.01,.3)
                ok=rng.random(len(x))>.2
                val=module.apply(model,x,ok)
                up=module.apply(model,y,ok,True)
                self.assertTrue(np.all(val<=up+lam*((x-y)**2).sum(1)+1e-10))
                self.assertTrue(np.all(val<=module.apply(model,y,~ok,True)+1.+1e-10))
    def test_pearson_and_pair(self):
        for _ in range(150):
            x=rng.normal(size=8);p=rng.dirichlet(np.ones(8));w=rng.uniform(size=8);w/=w@p
            t=rng.normal();a=np.exp(rng.normal())
            self.assertLessEqual((p*w)@x,t+a*(p@np.maximum(x-t,0)**2)+(p@(w*w))/(4*a)+1e-11)
            val=np.maximum(x-t,0.)
            self.assertGreaterEqual(p@np.outer(val,val)@p+1e-12,max(0.,p@x-t)**2)
    def test_guard(self):
        root=Path(os.environ.get('CHECK_REPO', str(REPO)))
        sys.path.insert(0,str(root/'experiments'))
        from run_inpac_v9_geant4_closure import r5_guard
        h=np.linspace(0,1,100)
        br=dict(w=np.ones(1),g_range=(0.,1.),beta_g=1.,rms_grad_tr=1.,L_g=1.)
        for other in (None,h[:,None]):
            b,e,t=r5_guard(br,h,h[:,None],other,.29,.1,B)
            self.assertTrue(t and b['mode']=='zero' and e==0 and not b['w'].any())
            b,e,t=r5_guard(br,h,h[:,None],other,.001,0.,B)
            self.assertTrue(not t and b is br and e>0)
    def test_no_failures_lost(self):
        A=design(np.ones((3,6)),np.array([True,False,True]))
        self.assertEqual(A[1,-1],1.);self.assertEqual(A[1,:-1].sum(),0.)
if __name__=='__main__':unittest.main()
