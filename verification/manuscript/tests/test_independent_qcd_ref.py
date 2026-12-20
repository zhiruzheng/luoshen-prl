import sys
import unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_independent_qcd_ref_exclusion import (
    certify_diff_3stream,
    compute_cost_ledger,
    predictable_betting_ucb,
    run_synthetic_3stream_check,
)


class IndependentQCDRefTests(unittest.TestCase):
    def test_3stream_mgf_identity(self):
        """Verify E[prod_i (1+b_S(c_S-S_i)) prod_j (1+b_G(c_G-G_j)) prod_k (1+b_H(c_H-H_k))] * exp(D*(sum mu - sum c)) <= 1."""
        rng = np.random.default_rng(12345)
        for _ in range(40):
            streams = []
            for m in (9, 15, 21):
                p = rng.dirichlet(np.ones(6))
                vals = rng.uniform(-0.8, 0.9, size=6)
                c = float(rng.uniform(-0.2, min(0.2, float(vals.max()) - 0.05)))
                streams.append((m, p, vals, c))
            D_max = 0.85 * min(m / max(float(vals.max()) - c, 1e-3) for m, _, vals, c in streams)
            D = float(rng.uniform(0.1 * D_max, D_max))
            mgf = 1.0
            excess = 0.0
            for m, p, vals, c in streams:
                b = D / m
                mgf *= float(p @ (1.0 + b * (c - vals))) ** m
                excess += float(p @ vals) - c
            self.assertLessEqual(mgf * np.exp(D * excess), 1.0 + 1e-12)

    def test_k1_rejects_second_readout_and_k2_requires_it(self):
        rng = np.random.default_rng(99)
        h = rng.uniform(0.0, 1.0, 40)
        g = rng.uniform(0.0, 0.8, 40)
        with self.assertRaises(ValueError):
            certify_diff_3stream("k1", h, g, g, g, h, h, g, g, g, h, (0.0, 0.8), 0.376)
        with self.assertRaises(ValueError):
            certify_diff_3stream("k2", h, g, None, g, h, h, g, None, g, h, (0.0, 0.8), 0.376)

    def test_support_violation_rejected(self):
        rng = np.random.default_rng(101)
        h = rng.uniform(0.0, 1.0, 40)
        g = rng.uniform(0.0, 0.8, 40)
        bad_h = h.copy()
        bad_h[0] = 1.05
        with self.assertRaises(ValueError):
            certify_diff_3stream("k1", h, g, None, g, bad_h, h, g, None, g, h, (0.0, 0.8), 0.376)

    def test_predictable_betting_ucb_coverage(self):
        rng = np.random.default_rng(2026)
        delta = 0.02
        mu = 0.14
        fails = 0
        n_rep = 400
        for _ in range(n_rep):
            x = rng.beta(1.4, 8.6, size=300)
            u = predictable_betting_ucb(x, delta)
            self.assertGreaterEqual(u, float(x.mean()) - 1e-9)
            self.assertLessEqual(u, 1.0)
            if mu > u:
                fails += 1
        self.assertLessEqual(fails, int(0.05 * n_rep))

    def test_synthetic_adversarial_boundary_validity(self):
        res = run_synthetic_3stream_check(n_rep=1000, seed=4242)
        self.assertIn("boundary_adv_pos_B376_k2", res)
        self.assertIn("boundary_adv_neg_B376_k2", res)
        for key, val in res.items():
            # Nominal 1-sided Type-I <= 0.05 (allow +3 sigma binomial slack on 1000 reps -> <= 0.072)
            self.assertLessEqual(val["false_excl_1s_rate"], 0.072, f"Type-I excess in {key}: {val}")
            # Nominal 2-sided coverage >= 0.95 (allow -3 sigma binomial slack -> >= 0.928)
            self.assertGreaterEqual(val["cov_2s_rate"], 0.928, f"Undercoverage in {key}: {val}")

    def test_cost_ledger_consistency(self):
        for mu in (40, 140, 200):
            led = compute_cost_ledger(mu)
            self.assertEqual(led["pu_12k"]["g4_hard_scatter_calls"], 12000)
            self.assertEqual(led["full_12k"]["g4_hard_scatter_calls"], 24000)
            self.assertEqual(led["truth_ref_py8_3329"]["g4_hard_scatter_calls"], 0)
            self.assertAlmostEqual(led["pu_eqcpu"]["det_cpu_rel_to_full"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
