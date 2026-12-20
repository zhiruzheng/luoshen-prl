# -*- coding: utf-8 -*-
"""Part A: Leak-free 5-fold CV weighted AUC verification on unique held-out events for the
truth GenParticle autopsy (`real_cpp_witness_truth_genparticle_autopsy.json`).
Part B: 20-trial R1/R3 null-coverage verification across all 5 Step-1 observables
(`real_cpp_step1_null_coverage.json`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parent
for _p in (_REPO_ROOT / "src", _EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
)
import run_partb_null


def run_part_a(base: Path) -> None:
    p_a = base / "results_real_cpp_k2" / "real_cpp_witness_truth_genparticle_autopsy.json"
    out_a = json.loads(p_a.read_text(encoding="utf-8"))
    d = np.load(base / "prod_data" / "run2_truth_genparticle_12k.npz")
    X, Y1, Y2 = d["X"].astype(np.float64), d["Y1"].astype(np.float64), d["Y2"].astype(np.float64)
    n_half = len(X) // 2
    X_tr, Y1_tr, Y2_tr = X[:n_half], Y1[:n_half], Y2[:n_half]
    X_te, Y1_te, Y2_te = X[n_half:], Y1[n_half:], Y2[n_half:]
    mu_y, sd_y = np.mean(Y1_tr, axis=0), np.std(Y1_tr, axis=0) + 1e-12
    Y1_tr_s, Y2_tr_s = (Y1_tr - mu_y) / sd_y, (Y2_tr - mu_y) / sd_y
    Y1_te_s, _ = (Y1_te - mu_y) / sd_y, (Y2_te - mu_y) / sd_y
    rff1 = RBFSampler(gamma=0.15, n_components=250, random_state=11).fit(Y1_tr_s)
    rff2 = RBFSampler(gamma=0.50, n_components=250, random_state=22).fit(Y1_tr_s)

    def phi(Ys: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(Ys), 1)), Ys, Ys ** 2, rff1.transform(Ys), rff2.transform(Ys)])

    P1_tr, P2_tr, P1_te = phi(Y1_tr_s), phi(Y2_tr_s), phi(Y1_te_s)
    G_pair = 0.5 * (P1_tr.T @ P2_tr + P2_tr.T @ P1_tr) / len(X_tr)
    rhs_tr = 0.5 * (P1_tr.T @ X_tr[:, 0] + P2_tr.T @ X_tr[:, 0]) / len(X_tr)
    eigv, eigu = np.linalg.eigh(G_pair)
    w_opt = np.linalg.solve((eigu * np.maximum(eigv, 0.0)) @ eigu.T + 0.003 * np.eye(G_pair.shape[0]), rhs_tr)
    r1_te = X_te[:, 0] - P1_te @ w_opt
    u = (r1_te - np.mean(r1_te)) / (np.std(r1_te) + 1e-12)

    def make_w(u_vec: np.ndarray, sign: float, B_target: float) -> np.ndarray:
        def f(c: float) -> float:
            w = np.maximum(1.0 + sign * c * u_vec, 0.0)
            w = w / np.mean(w)
            return float((np.sqrt(np.mean((w - 1.0) ** 2)) - B_target) ** 2)

        opt = minimize_scalar(f, bounds=(0.0, 3.0), method="bounded")
        w = np.maximum(1.0 + sign * opt.x * u_vec, 0.0)
        return w / np.mean(w)

    # Leak-free 5-fold CV weighted AUC on unique events (split events into 5 disjoint folds first)
    for B_val in [0.376, 0.465]:
        wp = make_w(u, +1.0, B_val)
        wm = make_w(u, -1.0, B_val)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for tr_i, va_i in kf.split(Y2_te):
            Xtr_c = np.vstack([Y2_te[tr_i], Y2_te[tr_i]])
            ytr_c = np.concatenate([np.ones(len(tr_i)), np.zeros(len(tr_i))])
            wtr_c = np.concatenate([wp[tr_i], wm[tr_i]])
            clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42)
            clf.fit(Xtr_c, ytr_c, sample_weight=wtr_c)
            p_va = clf.predict_proba(Y2_te[va_i])[:, 1]
            y_va = np.concatenate([np.ones(len(va_i)), np.zeros(len(va_i))])
            s_va = np.concatenate([p_va, p_va])
            w_va = np.concatenate([wp[va_i], wm[va_i]])
            aucs.append(float(roc_auc_score(y_va, s_va, sample_weight=w_va)))
        auc_clean = float(np.mean(aucs))
        out_a["witnesses"][f"B_{B_val:.3f}"]["auc_6D_indep_Y2"] = auc_clean
        print(f"[PART A LEAK-FREE AUC] B={B_val:.3f}: indep Y2 6D GBDT AUC = {auc_clean:.4f}", flush=True)
    p_a.write_text(json.dumps(out_a, indent=2), encoding="utf-8")


def main() -> None:
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
    run_part_a(base)
    print("\n=== [PART B] Verifying 20-trial R1/R3 null coverage on Step-1 observables ===", flush=True)
    run_partb_null.main()
    print("=== PART A AUC & PART B NULL COVERAGE DONE ===", flush=True)


if __name__ == "__main__":
    main()
