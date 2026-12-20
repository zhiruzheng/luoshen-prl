"""Exercise the released fixed R4 sampler in isolation from fitting dependencies."""
from __future__ import annotations
import ast, unittest
from pathlib import Path
import numpy as np
class FixedOrder(unittest.TestCase):
    def test_both_classes_in_both_folds(self):
        f=Path(__file__).resolve().parents[1]/'experiments'/'run_inpac_v6_profli_closures.py'
        node=next(a for a in ast.parse(f.read_text(encoding="utf8")).body if isinstance(a,ast.FunctionDef) and a.name=="_sample_obs_reg")
        target={"R1_Closure":{"Y":np.arange(16000)[:,None]},"ZW_sig":{"Y":100000+np.arange(6000)[:,None]}}
        ns={"np":np,"_G":{"obs":target},"N_OBS":12000}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),ns)
        def sample(i):return ns["_sample_obs_reg"]("R4_BoostedW_15pct",np.random.default_rng(i),True)[:,0]
        a=sample(1)
        np.testing.assert_array_equal(a,sample(2))
        self.assertEqual(np.unique(a).size,12000)
        self.assertEqual((a>=100000).sum(),1800)
        for fold in (a[:9000],a[9000:]):
            self.assertTrue((fold<100000).any() and (fold>=100000).any())
