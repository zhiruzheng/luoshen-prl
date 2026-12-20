"""Fixed quota versus iid tests with explicit endpoint and probability checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import math,itertools,unittest
import numpy as np
from stratified_betting import fixed_weights,fixed_endpoint


class FixedQuota(unittest.TestCase):
    def test_match_uniform(self):
        z=np.arange(20)>=17
        w=fixed_weights(z,.15)
        np.testing.assert_allclose(w,.05)
        v=np.linspace(-1,1,20);u=np.array([.4,.7,.2])
        spec=dict(c_s=.3,c_q=.1,cap_s=1.,cap_q=1.,D=2.,constant=.03,delta=.025)
        a=fixed_endpoint(u,v,weights=w,**spec)
        direct=.03+.4+(math.log(40)-np.log1p(2*(.3-u)/3).sum()-np.log1p(.1*(.1-v)).sum())/2
        self.assertAlmostEqual(a['value'],direct)
        self.assertEqual(a['capped'],0)

    def test_imbalance(self):
        z=np.array([0]*18+[1]*2)
        w=fixed_weights(z,.15)
        self.assertAlmostEqual(w@z,.15)
        self.assertAlmostEqual(z.mean(),.10)
        specs=dict(c_s=0.,c_q=0.,cap_s=1.,cap_q=1.,D=18.,delta=.025,constant=0.)
        r=fixed_endpoint(np.zeros(24),z,weights=w,**specs)
        self.assertEqual(r['capped'],1)
        self.assertAlmostEqual(r['D'],.95/.075)
        self.assertGreaterEqual(r['min_factor'],.05-1.e-14)
        r2=fixed_endpoint(np.zeros(24),z[::-1],weights=w[::-1],**specs)
        self.assertAlmostEqual(r['value'],r2['value'])

    def test_exact_enumeration(self):
        # Two independent MC rows. Three background and one signal row.
        probs=np.array([.1,.1,.35,.35,.35,.92])
        w=fixed_weights([0,0,0,1],.15)
        truth=.1+.85*.35+.15*.92
        spec=dict(c_s=.15,c_q=.22,cap_s=1.,cap_q=1.,D=2.,constant=0.,delta=.2)
        p_fail=expected_pivot=total=0.
        for seq in itertools.product((0,1),repeat=len(probs)):
            x=np.array(seq)
            p=float(np.prod(np.where(x,probs,1-probs)))
            obs=fixed_endpoint(x[:2],x[2:],weights=w,**spec)
            total+=p
            p_fail+=p*(obs['value']<truth)
            expected_pivot+=p*math.exp(obs['D']*(truth-obs['value']))/spec['delta']
        self.assertAlmostEqual(total,1)
        self.assertLessEqual(expected_pivot,1+1e-12)
        self.assertLessEqual(p_fail,spec['delta'])

    def test_reject_unsafe_inputs(self):
        for z in [[],[0,0],[1],[0,2],[0,np.nan]]:
            with self.assertRaises(ValueError):fixed_weights(z,.15)
        with self.assertRaises(ValueError):fixed_weights([0,1],1.)
        specs=dict(c_s=0.,c_q=0.,cap_s=1.,cap_q=1.,D=18.,delta=.025,constant=0.)
        for w in ([0.,1.],[-1.,2.],[.5,.51],[1.],[np.nan,1.]):
            with self.assertRaises(ValueError):fixed_endpoint([0,1],[0,1],weights=w,**specs)
        with self.assertRaises(ValueError):fixed_endpoint([0,1.01],[0,1],weights=[.5,.5],**specs)

    def test_no_rate_from_validity_alone(self):
        a=fixed_endpoint(np.zeros(100),np.zeros(100),weights=np.full(100,.01),
                         c_s=0.,c_q=0.,cap_s=1.,cap_q=1.,D=1.,constant=0.,delta=.025)
        self.assertAlmostEqual(a['value'],math.log(40))
        self.assertEqual(a['bend_q']+a['bend_s'],0.)
