import math,unittest
from audit import intervals,signed,certificate
class Check(unittest.TestCase):
    def test_touch(self):
        self.assertEqual(signed(.06,.14,.03,.06),(0,0))
        self.assertEqual(signed(.01,.03,.03,.06),(0,0))
    def test_directions(self):
        self.assertEqual(signed(.06001,.14,.03,.06),(1,0))
        self.assertEqual(signed(.01,.02999,.03,.06),(0,1))
    def test_one_miss(self):
        self.assertEqual(sum(sum(signed(x,.12,.03,.06)) for x in [.08]*31+[.04]),31)
    def test_uncertain_constant(self):
        a={'n':500,'mean':0,'sd':0,'L':-1,'H':1}
        x,y=intervals(a,.05/1400)
        self.assertTrue(x<0<y)
        self.assertAlmostEqual(y,14*math.log(56000)/(3*499))
    def test_wrong_eb(self):
        a={'n':500,'mean':0,'sd':0,'L':-1,'H':1,'lo':0,'hi':0}
        with self.assertRaises(AssertionError):certificate({'signal':a})
    def test_edges(self):
        self.assertEqual(intervals(dict(n=2,mean=.5,sd=.5,L=0,H=1),.05/1400),(0,1))
if __name__=='__main__':unittest.main()
