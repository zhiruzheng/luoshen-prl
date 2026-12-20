"""A variance correction need not preserve positive-part quadratic expectations."""
import unittest,itertools,math
def enumerate_dual():
    E=var=raw=0.
    for r,(a,pa),(b,pb) in itertools.product((-1,1), *(((-20,.005),(0,.99),(20,.005)),)*2):
        q=.5*pa*pb
        bar=r+.5*(a+b)
        z=bar/math.sqrt(3.)
        var+=q*z*z
        E+=q*max(z+1.75,0.)**2
        raw+=q*max(bar+1.75,0.)**2
    return var,E,2*(math.sqrt((1+.465**2)*E)-1.75),2*.465,raw
class Dual(unittest.TestCase):
    def test_proxy_is_not_an_upper_bound(self):
        var,E,w,attained,raw=enumerate_dual()
        self.assertAlmostEqual(var,1.)
        self.assertAlmostEqual(E,3.896525,places=6)
        self.assertAlmostEqual(w,.85387,places=5)
        self.assertLess(w,attained)
        self.assertGreaterEqual(raw,1+1.75**2)
if __name__=='__main__':print(enumerate_dual())
