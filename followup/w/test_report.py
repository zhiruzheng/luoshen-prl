"""Small regression cases and tamper checks for the published W analysis."""
import unittest,sys,math,tempfile,shutil
from pathlib import Path
import report as r
def make(lo,hi):return dict(lo=lo,hi=hi,reflo=.05,refhi=.07)
class Decisions(unittest.TestCase):
    def test_touch_is_not_exclusion(self):
        for z in [make(.07,.08),make(.03,.05),make(.02,.09)]:
            self.assertEqual(r.signed(z)['excluded'],0)
    def test_charge_both_tails(self):
        self.assertEqual(r.signed(make(.071,.092))['up'],1)
        self.assertEqual(r.signed(make(.03,.049))['down'],1)
        self.assertEqual(r.signed(make(.065,.079))['up'],0)
        self.assertAlmostEqual(r.signed(make(.065,.079))['margin'],-.005)
        self.assertAlmostEqual(r.signed(make(.065,.079))['joint_width'],.034)
    def test_one_miss(self):
        rows=[make(.071,.08)]*19+[make(.069,.08)]
        self.assertEqual(sum(r.signed(u)['up'] for u in rows),19)
    def test_zero_is_uncertain(self):
        self.assertAlmostEqual(r.ci(0,20)[1],1-.025**(1/20))
        self.assertAlmostEqual(r.ci(20,20)[0],.025**(1/20))
    def test_matched_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            source=r.R
            try:
                r.R=Path(t)
                shutil.copyfile(source/'matched_sides.csv',r.R/'matched_sides.csv')
                rows=r.read(source/'matched_rows.csv')
                rows[0]['q']='wrong'
                r.write(r.R/'matched_rows.csv',rows)
                with self.assertRaises(AssertionError):r.W('matched',r.R)
            finally:r.R=source
    def test_wrong_units_rejected(self):
        with self.assertRaises(AssertionError):r.signed(make(7.1,8.2))
if __name__=='__main__':
    if not __debug__:raise ValueError('Use Python without -O.')
    unittest.main()
