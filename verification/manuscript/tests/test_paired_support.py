import unittest,sys,itertools,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from paired_support import moment_scores,upper_nonnegative_mean,support_at_radius
class PairedSupport(unittest.TestCase):
    def test_exact_counterexample_and_frozen_slack(self):
        p=[];x=[];y=[];latent=[]
        for r,(a,pa),(b,pb) in itertools.product((-1.,1.),*(((-20.,.005),(0.,.99),(20.,.005)),)*2):
            latent.append(r);p.append(.5*pa*pb);x.append(r+a);y.append(r+b)
        B=.465;v=1.75
        self.assertAlmostEqual(float(np.dot(p,moment_scores(x,y,1,v,0))),4.0625)
        for s in (-1,1):
            for v in (-1.6,-.5,0.,.25,1.75,1./B):
                best=np.maximum(0.,-s*np.array(latent)-v)
                exact=np.dot(p,np.maximum(0.,s*np.array(latent)+v)**2)
                self.assertAlmostEqual(np.dot(p,moment_scores(x,y,s,v,best)),exact,places=12)
                for slack in (0.,best+.2,np.where(np.array(latent)>0.,0.,.85)):
                    self.assertGreaterEqual(np.dot(p,moment_scores(x,y,s,v,slack))+1.e-12,exact)
            self.assertAlmostEqual(support_at_radius(np.dot(p,moment_scores(x,y,s,1./B,0.)),B,1./B),B,places=12)
    def test_exact_discrete_coverage(self):
        # Signed observations with a nonnegative mean. Enumerate every binomial count.
        for n in (1,4,25,100):
            for p in (.35,.5,.78,.95,1.):
                mu=3.*p-1.
                for delta in (.05,.2):
                    miss=0.
                    for i in range(n+1):
                        u=upper_nonnegative_mean([2.]*i+[-1.]*(n-i),2.,delta)
                        if u<mu:miss+=math.comb(n,i)*p**i*(1.-p)**(n-i)
                    self.assertLessEqual(miss,delta+1.e-12)
    def test_refuse_invalid(self):
        for z in ([1.,2.1],[],[1.,float('nan')]):
            with self.assertRaises(ValueError):upper_nonnegative_mean(z,2.,.05)
        with self.assertRaises(ValueError):moment_scores([1],[0],1,.5,-.01)
if __name__=='__main__':unittest.main()
