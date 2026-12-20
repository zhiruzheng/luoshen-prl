import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from coverage_ledger import count_hits,make_series
class Counts(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(trial=i,lo=0.,hi=1.,truth=float(i%2)) for i in range(20)]
    def test_one_miss(self):
        self.assertEqual(count_hits(self.rows),20)
        self.rows[7]["truth"]=1.01
        self.assertEqual(count_hits(self.rows),19)
    def test_missing(self):
        self.assertIsNone(count_hits(None))
        for bad in [self.rows[1:],self.rows[:-1]+self.rows[:1],self.rows+[self.rows[0]]]:
            with self.assertRaises(ValueError):count_hits(bad)
    def test_invalid(self):
        for attr,x in [('lo',2.),('truth',float('nan')),('hi',float('inf')),('width',.2)]:
            with self.assertRaises(ValueError):count_hits([dict(r,**{attr:x}) for r in self.rows])
        with self.assertRaises(ValueError):count_hits(self.rows,width=.5)
    def test_s6_integration(self):
        x=[dict(tr=i,lo_k2=0.,hi_k2=1.,truth=float(i==3)*2,w_k2=1.) for i in range(20)]
        self.assertEqual(count_hits(make_series(x,"k2"),width=1.),19)
