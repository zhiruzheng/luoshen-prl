"""Finite-law, sign and range tests for the fixed-predictor sufficient condition."""
import sys, unittest, pathlib, itertools, math
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from signed_residual import signed_bracket

class TestResidualBracket(unittest.TestCase):
    def evaluate(self,**changes):
        args=dict(nominal=(0.,0.),signal=(.4,.4),witness=(0.,0.),
                  lower_product=.8,center=0.,residual_range=(-1.,1.),
                  missing_upper=0.,radius=.465,fraction=.15)
        args.update(changes)
        return signed_bracket(**args)

    def test_finite_law_support(self):
        p=[.06,.15,.24,.55];r=[.22,-.8,.04,.71];v=[-1,-1,1,1]
        E=lambda a:sum(x*y for x,y in zip(a,p))
        m=E(r);c=.27
        for B in [0.,.376,.465,.5]:
            for s in [-1,1]:
                d=[1+s*B*(u-E(v)) for u in v]
                self.assertGreaterEqual(min(d),0)
                self.assertAlmostEqual(E(d),1.)
                self.assertLessEqual(E([(q-1)**2 for q in d]),B**2+1e-12)
                w=self.evaluate(radius=B,nominal=(m,m),witness=(E(v),E(v)),
                     lower_product=E([a*(b-c) for a,b in zip(v,r)]),center=c)
                self.assertAlmostEqual(w['attainable_lower'],s*(E([a*b for a,b in zip(d,r)])-m))
    def test_only_one_side_can_pass(self):
        self.assertEqual(self.evaluate()['both'],1)
        for s in [1.,-1.]:
            z=self.evaluate(signal=(s,s),lower_product=.01)
            self.assertEqual(z['both'],0)
            self.assertEqual(z['positive'],int(s<0))
            self.assertEqual(z['negative'],int(s>0))
    def test_corners_and_selection(self):
        u=(-.3,.7);b=(-.5,.8);w=(-.1,.4)
        for c in [-.6,0,.8]:
            z=self.evaluate(nominal=u,signal=w,witness=b,center=c,missing_upper=.021)
            self.assertAlmostEqual(z['selection_cost'],.85*.021*2.)
            self.assertLessEqual(z['plus_margin'],self.evaluate(nominal=u,signal=w,witness=b,center=c)['plus_margin'])
            for m,q,t in itertools.product(u,b,w):
                for s,tag in ((-1,'minus_margin'),(1,'plus_margin')):
                    self.assertLessEqual(z[tag],.465*(.8-q*(m-c))-.15*s*(t-m)-.85*.021*2.+1e-13)
    def test_invalid_inputs(self):
        for changes in [dict(radius=.5001),dict(radius=-.1),dict(missing_upper=-.01),
                        dict(signal=(.1,-.1)),dict(witness=(-1.1,.3)),dict(nominal=(0,math.inf)),
                        dict(lower_product=math.nan),dict(center=1.1),dict(fraction=2.)]:
            with self.assertRaises(ValueError):self.evaluate(**changes)

if __name__=='__main__':unittest.main()
