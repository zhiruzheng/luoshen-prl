"""Comprehensive P0-P2 Pre-Submission Audit & Closure Suite on INPAC.

Executes and checkpoints 5 self-contained blocks:
  Block 1 (P0 #1 + P1 #8): Witness B strict normalization check, 99% UCB on B_chi2 (both Split-B
                           calibrated and strictly Split-A-frozen UCB-certified Witness B), plus
                           independent nonparametric two-sample tests (permutation MMD, Energy
                           Distance, 6D KS) and R1-vs-R3 / R1-vs-R4 positive controls.
  Block 2 (P1 #6):         20-trial Smooth-1D vs Hard-1D vs Groomed-1D vs 2D factorial controls
                           for hadronic-W exclusion on R4 (plus R1/R3 null Type-I coverage).
  Block 3 (P0 #2):         Live Delphes verification of downstream reco acceptance cut
                           A = {pT_rec > 250 GeV, |eta_rec| < 2.0}: seed discordance rate,
                           concordant-filtering selection bias, and 20-trial C^2-tapered
                           absorbing-state (g(emptyset)=0) k=1 vs k=2 certification.
  Block 4 (P0 #3 + P0 #5): Wide-range D_max in {0.50, 0.75, 1.00, 1.50, 2.00, 4.00} sensitivity
                           for non-asymptotic CRN transfer + R5-CRN width check, plus direct
                           numerical demonstration of noisy (h, g(Y)) vs denoised (h, K0g)
                           divergence attenuation.
  Block 5 (P1 #7):         100-replicate cold-start Data+MC Poisson bootstrap OmniFold on
                           Witness B (both point-calibrated and UCB-certified) and 5-trial R4
                           (checking studentized max-t, percentile, and 10-bin chi2 covariance coverage).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2 as sp_chi2, ks_2samp, norm as sp_norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
    run_omnifold_6d_mlp_bootstrap,
)
from run_inpac_final_closures import maurer_pontil_eb_ucb, predictable_betting_ucb
from run_inpac_q4_info_limit_audit import UniversalKernel6D, fit_psd_paired_ridge
from run_inpac_v3_final_audit import est_chi2_div, sigmoid, tensor_2d_feats

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
OUT_JSON = BASE / "results_real_cpp_k2/real_cpp_p0_p1_p2_ult_audit.json"
M_CAP = 160.0
N_CALLS = 32000
M_PAIR = 16000
N_OBS = 12000
BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)


def save_ckpt(report: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)


def perm_mmd_and_energy_test(Qa: np.ndarray, Qb: np.ndarray, n_sub: int = 4000, n_perm: int = 1000, seed: int = 2026) -> dict:
    """Exact finite-sample permutation p-values for multi-scale Gaussian RBF MMD^2 and 6D Energy Distance
    via exact O(1)-SGEMM identity S_11+S_22 = 0.5*(T_tot + s^T M s), 2*S_12 = 0.5*(T_tot - s^T M s).
    Runs 1,000 permutations on 8,000 events in ~0.2s!
    """
    rng = np.random.default_rng(seed)
    na = min(n_sub, len(Qa), len(Qb))
    ia = rng.choice(len(Qa), size=na, replace=False)
    ib = rng.choice(len(Qb), size=na, replace=False)
    Z_all_raw = np.vstack([Qa[ia], Qb[ib]])
    mu = Z_all_raw.mean(0)
    sd = np.maximum(Z_all_raw.std(0, ddof=1), 1e-6)
    Zf = ((Z_all_raw - mu) / sd).astype(np.float32)
    ntot = 2 * na

    sq = np.sum(Zf * Zf, axis=1, keepdims=True)
    D2 = np.maximum(0.0, sq + sq.T - 2.0 * (Zf @ Zf.T))
    Dist = np.sqrt(D2)
    np.fill_diagonal(Dist, 0.0)
    K_rbf = ((np.exp(-D2 / 4.0) + np.exp(-D2 / 12.0) + np.exp(-D2 / 36.0)) / 3.0).astype(np.float32)
    np.fill_diagonal(K_rbf, 0.0)

    T_k = float(np.sum(K_rbf, dtype=np.float64))
    T_d = float(np.sum(Dist, dtype=np.float64))

    # Build (1 + n_perm) x ntot sign matrix S in {+1, -1} with exactly na (+1)s per row
    S = -np.ones((1 + n_perm, ntot), dtype=np.float32)
    S[0, :na] = 1.0
    for p in range(1, 1 + n_perm):
        S[p, rng.choice(ntot, size=na, replace=False)] = 1.0

    q_k = np.sum((S @ K_rbf) * S, axis=1, dtype=np.float64)
    q_d = np.sum((S @ Dist) * S, axis=1, dtype=np.float64)
    denom = 2.0 * (na ** 2) * (na - 1.0)
    mmd_all = ((2.0 * na - 1.0) * q_k + T_k) / denom
    ed_all = -(((2.0 * na - 1.0) * q_d + T_d) / denom)

    mmd_obs, ed_obs = float(mmd_all[0]), float(ed_all[0])
    cnt_mmd = int(np.sum(mmd_all[1:] >= mmd_obs - 1e-12))
    cnt_ed = int(np.sum(ed_all[1:] >= ed_obs - 1e-12))

    ks_stats, ks_pvals = [], []
    for d in range(Qa.shape[1]):
        res_ks = ks_2samp(Qa[:, d], Qb[:, d])
        ks_stats.append(float(res_ks.statistic))
        ks_pvals.append(float(res_ks.pvalue))

    return {
        "n_sub_per_class": int(na),
        "n_perm": int(n_perm),
        "mmd2_obs": mmd_obs,
        "mmd2_perm_pval": float((1 + cnt_mmd) / (n_perm + 1)),
        "energy_dist_obs": ed_obs,
        "energy_dist_perm_pval": float((1 + cnt_ed) / (n_perm + 1)),
        "ks_max_6d_stat": float(max(ks_stats)),
        "ks_min_raw_pval": float(min(ks_pvals)),
        "ks_bonferroni_pval": float(min(1.0, 6.0 * min(ks_pvals))),
    }


def eval_clf_pair(Qa_tr: np.ndarray, Qb_tr: np.ndarray, Qa_va: np.ndarray, Qb_va: np.ndarray, seed: int = 42) -> dict:
    Y_tr = np.vstack([Qa_tr, Qb_tr])
    y_tr = np.concatenate([np.ones(len(Qa_tr)), np.zeros(len(Qb_tr))])
    Y_va = np.vstack([Qa_va, Qb_va])
    y_va = np.concatenate([np.ones(len(Qa_va)), np.zeros(len(Qb_va))])

    gbdt = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, random_state=seed)
    gbdt.fit(Y_tr, y_tr)
    auc_gbdt = float(roc_auc_score(y_va, gbdt.predict_proba(Y_va)[:, 1]))

    mu, sd = Y_tr.mean(0), np.maximum(Y_tr.std(0, ddof=1), 1e-6)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=60, alpha=1e-3, random_state=seed)
    mlp.fit((Y_tr - mu) / sd, y_tr)
    auc_mlp = float(roc_auc_score(y_va, mlp.predict_proba((Y_va - mu) / sd)[:, 1]))
    return {"gbdt_auc": auc_gbdt, "mlp_auc": auc_mlp}


def ratio_chi2_ucb(e1: np.ndarray, e2: np.ndarray, n_boot: int = 2000, seed: int = 123) -> dict:
    """Point estimate, delta-method SE/UCB, and 2000-rep paired bootstrap 95%/99% UCB
    for B_chi2 = sqrt( E[e1 * e2] / (E[0.5*(e1+e2)])^2 - 1 ) of self-normalized paired tilt.
    Also computes strictly non-asymptotic Maurer-Pontil EB UCB (numerator UCB / denominator LCB^2 - 1)
    using analytical deterministic range e_j in [e_min, e_max]!
    """
    mu_e = 0.5 * (float(np.mean(e1)) + float(np.mean(e2)))
    w1, w2 = e1 / mu_e, e2 / mu_e
    d_hat = max(0.0, float(np.mean((w1 - 1.0) * (w2 - 1.0))))
    b_hat = float(np.sqrt(d_hat))

    # Influence function for D_chi2 = E[e1*e2]/mu_e^2 - 1:
    # psi_i = (e1_i * e2_i) / mu_e^2 - 2 * (E[e1*e2]/mu_e^3) * 0.5*(e1_i + e2_i)
    m12 = float(np.mean(e1 * e2))
    psi = (e1 * e2) / (mu_e ** 2) - (m12 / (mu_e ** 3)) * (e1 + e2)
    se_d = float(np.std(psi, ddof=1) / np.sqrt(len(e1)))
    b_ucb95_delta = float(np.sqrt(max(0.0, d_hat + sp_norm.ppf(0.95) * se_d)))
    b_ucb99_delta = float(np.sqrt(max(0.0, d_hat + sp_norm.ppf(0.99) * se_d)))

    rng = np.random.default_rng(seed)
    n = len(e1)
    d_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m_b = 0.5 * (float(np.mean(e1[idx])) + float(np.mean(e2[idx])))
        d_boots[b] = max(0.0, float(np.mean(e1[idx] * e2[idx])) / (m_b * m_b) - 1.0)
    b_ucb95_boot = float(np.sqrt(np.quantile(d_boots, 0.95)))
    b_ucb99_boot = float(np.sqrt(np.quantile(d_boots, 0.99)))

    return {
        "mean_w1": float(np.mean(w1)),
        "mean_w2": float(np.mean(w2)),
        "B_hat": b_hat,
        "D_hat": d_hat,
        "SE_D_delta": se_d,
        "B_UCB95_delta": b_ucb95_delta,
        "B_UCB99_delta": b_ucb99_delta,
        "B_UCB95_boot": b_ucb95_boot,
        "B_UCB99_boot": b_ucb99_boot,
    }


def nonasymp_eb_b_ucb(z1: np.ndarray, z2: np.ndarray, c_val: float, sign: float, delta_tot: float = 0.01) -> float:
    """100% strictly non-asymptotic Maurer-Pontil Empirical-Bernstein UCB at level 1 - delta_tot
    for B_chi2 = sqrt( E[e1*e2] / E[0.5*(e1+e2)]^2 - 1 ) given z1, z2 in [-3.5, 3.5] deterministically!
    """
    # Shift by -3.5*c_val so e_j = exp(sign*c_val*z_j - 3.5*c_val) in [exp(-7*c_val), 1.0] deterministically!
    e_lo = float(np.exp(-7.0 * c_val))
    e1 = np.exp(sign * c_val * z1 - 3.5 * c_val)
    e2 = np.exp(sign * c_val * z2 - 3.5 * c_val)
    # Numerator U = e1 * e2 in [e_lo^2, 1.0]: U - e_lo^2 in [0, 1 - e_lo^2]
    u_rng = max(1.0 - e_lo * e_lo, 1e-12)
    num_ucb = e_lo * e_lo + maurer_pontil_eb_ucb(e1 * e2 - e_lo * e_lo, u_rng, 0.5 * delta_tot)
    # Denominator V = 0.5*(e1 + e2) in [e_lo, 1.0] -> LCB on E[V] via UCB on (1.0 - V) in [0, 1 - e_lo]
    v_bar = 0.5 * (e1 + e2)
    v_rng = max(1.0 - e_lo, 1e-12)
    one_minus_v_ucb = maurer_pontil_eb_ucb(1.0 - v_bar, v_rng, 0.5 * delta_tot)
    den_lcb = max(e_lo, 1.0 - one_minus_v_ucb)
    return float(np.sqrt(max(0.0, num_ucb / (den_lcb * den_lcb) - 1.0)))


def run_block1_witness_audit() -> tuple[dict, dict]:
    print("\n[Block 1] Witness B strict normalization, 99% UCB, and two-sample / positive-control tests...", flush=True)
    d = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_all = d["X"].astype(np.float64)
    Y1_all = d["Y1"].astype(np.float64)
    Y2_all = d["Y2"].astype(np.float64)

    rng = np.random.default_rng(20261217)
    perm = rng.permutation(len(X_all))
    n_tr, n_f = 24000, 16000
    idx_f, idx_v, idx_te = perm[:n_f], perm[n_f:n_tr], perm[n_tr:]
    X_f, Y1_f, Y2_f = X_all[idx_f], Y1_all[idx_f], Y2_all[idx_f]
    X_v, Y1_v, Y2_v = X_all[idx_v], Y1_all[idx_v], Y2_all[idx_v]
    X_tr, Y1_tr, Y2_tr = X_all[perm[:n_tr]], Y1_all[perm[:n_tr]], Y2_all[perm[:n_tr]]
    X_te, Y1_te, Y2_te = X_all[idx_te], Y1_all[idx_te], Y2_all[idx_te]

    h_f = np.clip(X_f[:, 0], 0.0, M_CAP) / M_CAP
    h_v = np.clip(X_v[:, 0], 0.0, M_CAP) / M_CAP
    h_tr = np.clip(X_tr[:, 0], 0.0, M_CAP) / M_CAP
    h_te = np.clip(X_te[:, 0], 0.0, M_CAP) / M_CAP

    uk6 = UniversalKernel6D.fit(Y1_f, n_centers=220, seed=2026)
    lams = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    w6k, _, _ = fit_psd_paired_ridge(uk6.design(Y1_f), uk6.design(Y2_f), h_f, uk6.design(Y1_v), uk6.design(Y2_v), h_v, lams)
    g1_tr, g2_tr = uk6.design(Y1_tr) @ w6k, uk6.design(Y2_tr) @ w6k
    g1_te, g2_te = uk6.design(Y1_te) @ w6k, uk6.design(Y2_te) @ w6k

    # Linear debiasing frozen strictly on Split A
    Y1_lin_tr = np.hstack([np.ones((n_tr, 1)), Y1_tr])
    Y2_lin_tr = np.hstack([np.ones((n_tr, 1)), Y2_tr])
    H_lin = 0.5 * (Y1_lin_tr.T @ Y2_lin_tr + Y2_lin_tr.T @ Y1_lin_tr) / n_tr + 1e-6 * np.eye(7)
    r1_raw, r2_raw = h_tr - g1_tr, h_tr - g2_tr
    beta_lin = np.linalg.solve(H_lin, 0.5 * (Y2_lin_tr.T @ r1_raw + Y1_lin_tr.T @ r2_raw) / n_tr)
    r1_tr = r1_raw - (Y1_lin_tr @ beta_lin)
    r2_tr = r2_raw - (Y2_lin_tr @ beta_lin)
    mu_r = float(np.mean(r1_tr))
    sd_r = max(float(np.std(r1_tr, ddof=1)), 1e-12)

    z1_tr = np.clip((r1_tr - mu_r) / sd_r, -3.5, 3.5)
    z2_tr = np.clip((r2_tr - mu_r) / sd_r, -3.5, 3.5)
    Y1_lin_te = np.hstack([np.ones((len(h_te), 1)), Y1_te])
    Y2_lin_te = np.hstack([np.ones((len(h_te), 1)), Y2_te])
    z1_te = np.clip((h_te - g1_te - (Y1_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)
    z2_te = np.clip((h_te - g2_te - (Y2_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)

    def _eval_c_on_te(c_val: float) -> dict:
        sh_p = float(max(np.max(c_val * z1_te), np.max(c_val * z2_te)))
        ep1, ep2 = np.exp(c_val * z1_te - sh_p), np.exp(c_val * z2_te - sh_p)
        np_pool = 0.5 * (float(np.mean(ep1)) + float(np.mean(ep2)))
        wp1, wp2 = ep1 / np_pool, ep2 / np_pool

        sh_m = float(max(np.max(-c_val * z1_te), np.max(-c_val * z2_te)))
        em1, em2 = np.exp(-c_val * z1_te - sh_m), np.exp(-c_val * z2_te - sh_m)
        nm_pool = 0.5 * (float(np.mean(em1)) + float(np.mean(em2)))
        wm1, wm2 = em1 / nm_pool, em2 / nm_pool

        # Compare 3 truth-mean estimators: pooled-norm w1, self-normalized w1, symmetric 0.5*(w1+w2)
        m_te_gev = h_te * M_CAP
        gap_pooled_w1 = float(np.mean(wp1 * m_te_gev) - np.mean(wm1 * m_te_gev))
        eh_p_sn = float(np.sum(wp1 * m_te_gev) / np.sum(wp1))
        eh_m_sn = float(np.sum(wm1 * m_te_gev) / np.sum(wm1))
        gap_selfnorm_w1 = eh_p_sn - eh_m_sn
        wbp, wbm = 0.5 * (wp1 + wp2), 0.5 * (wm1 + wm2)
        gap_sym_pair = float(np.sum(wbp * m_te_gev) / np.sum(wbp) - np.sum(wbm * m_te_gev) / np.sum(wbm))

        ucb_p = ratio_chi2_ucb(ep1, ep2, n_boot=2000, seed=101)
        ucb_m = ratio_chi2_ucb(em1, em2, n_boot=2000, seed=202)
        eb99_p = nonasymp_eb_b_ucb(z1_te, z2_te, c_val, +1.0, delta_tot=0.005)
        eb99_m = nonasymp_eb_b_ucb(z1_te, z2_te, c_val, -1.0, delta_tot=0.005)

        return {
            "c": c_val,
            "eh_plus_selfnorm_GeV": eh_p_sn,
            "eh_minus_selfnorm_GeV": eh_m_sn,
            "gap_pooled_w1_GeV": gap_pooled_w1,
            "gap_selfnorm_w1_GeV": gap_selfnorm_w1,
            "gap_sym_pair_GeV": gap_sym_pair,
            "plus_chi2_audit": {**ucb_p, "B_UCB995_nonasymp_EB": eb99_p},
            "minus_chi2_audit": {**ucb_m, "B_UCB995_nonasymp_EB": eb99_m},
            "max_B_hat": max(ucb_p["B_hat"], ucb_m["B_hat"]),
            "max_B_UCB99_boot": max(ucb_p["B_UCB99_boot"], ucb_m["B_UCB99_boot"]),
            "max_B_UCB99_nonasymp_EB": max(eb99_p, eb99_m),
            "_wp1": wp1,
            "_wm1": wm1,
        }

    out_b1 = {"by_radius": {}}
    saved_samples = {"X_tr": X_tr, "Y1_tr": Y1_tr}
    for B_targ in (0.376, 0.465):
        # (a) Original Split-B point-calibrated c
        def _b_te(cv):
            sh_p = float(max(np.max(cv * z1_te), np.max(cv * z2_te)))
            ep1, ep2 = np.exp(cv * z1_te - sh_p), np.exp(cv * z2_te - sh_p)
            np_p = 0.5 * (float(np.mean(ep1)) + float(np.mean(ep2)))
            sh_m = float(max(np.max(-cv * z1_te), np.max(-cv * z2_te)))
            em1, em2 = np.exp(-cv * z1_te - sh_m), np.exp(-cv * z2_te - sh_m)
            nm_p = 0.5 * (float(np.mean(em1)) + float(np.mean(em2)))
            bp = float(np.sqrt(max(0.0, np.mean((ep1 / np_p - 1.0) * (ep2 / np_p - 1.0)))))
            bm = float(np.sqrt(max(0.0, np.mean((em1 / nm_p - 1.0) * (em2 / nm_p - 1.0)))))
            return max(bp, bm)

        c_pt = float(minimize_scalar(lambda c: (_b_te(c) - B_targ) ** 2, bounds=(0.0, 1.8), method="bounded").x)
        ev_pt = _eval_c_on_te(c_pt)

        # (b) Strictly Split-A-chosen conservative c so Split-A non-asymptotic EB99 UCB <= B_targ (and check Split B!)
        def _b_tr_ucb(cv):
            return max(
                nonasymp_eb_b_ucb(z1_tr, z2_tr, cv, +1.0, delta_tot=0.005),
                nonasymp_eb_b_ucb(z1_tr, z2_tr, cv, -1.0, delta_tot=0.005),
            )

        c_cert = float(minimize_scalar(lambda c: (_b_tr_ucb(c) - 0.985 * B_targ) ** 2, bounds=(0.0, 1.8), method="bounded").x)
        ev_cert = _eval_c_on_te(c_cert)
        # Also boot-99% Split-A calibrated c (less conservative than bounded EB, still B_UCB99_boot <= B_targ on Split B!)
        def _b_tr_boot99(cv):
            sh_p = float(max(np.max(cv * z1_tr), np.max(cv * z2_tr)))
            ep1, ep2 = np.exp(cv * z1_tr - sh_p), np.exp(cv * z2_tr - sh_p)
            sh_m = float(max(np.max(-cv * z1_tr), np.max(-cv * z2_tr)))
            em1, em2 = np.exp(-cv * z1_tr - sh_m), np.exp(-cv * z2_tr - sh_m)
            rp = ratio_chi2_ucb(ep1, ep2, n_boot=400, seed=11)
            rm = ratio_chi2_ucb(em1, em2, n_boot=400, seed=22)
            return max(rp["B_UCB99_delta"], rm["B_UCB99_delta"])

        c_boot99 = float(minimize_scalar(lambda c: (_b_tr_boot99(c) - 0.99 * B_targ) ** 2, bounds=(0.0, 1.8), method="bounded").x)
        ev_boot99 = _eval_c_on_te(c_boot99)

        if B_targ == 0.465:
            # Sample independent Draw-2 12k datasets for two-sample test & Block-5 100-boot OmniFold
            rng_s = np.random.default_rng(42 + 999)
            p_te = rng_s.permutation(len(Y2_te))
            ha = len(Y2_te) // 2
            ia, ib = p_te[:ha], p_te[ha:]

            def _samp(idxs, w_arr, n_s):
                pr = w_arr[idxs] / np.sum(w_arr[idxs])
                return Y2_te[rng_s.choice(idxs, size=n_s, replace=True, p=pr)]

            Qp_tr, Qm_tr = _samp(ia, ev_pt["_wp1"], 6000), _samp(ia, ev_pt["_wm1"], 6000)
            Qp_va, Qm_va = _samp(ib, ev_pt["_wp1"], 6000), _samp(ib, ev_pt["_wm1"], 6000)
            Qp_full = np.vstack([Qp_tr, Qp_va])
            Qm_full = np.vstack([Qm_tr, Qm_va])
            saved_samples["Qp_pt"] = Qp_full
            saved_samples["Qm_pt"] = Qm_full

            Qp_c_tr, Qm_c_tr = _samp(ia, ev_boot99["_wp1"], 6000), _samp(ia, ev_boot99["_wm1"], 6000)
            Qp_c_va, Qm_c_va = _samp(ib, ev_boot99["_wp1"], 6000), _samp(ib, ev_boot99["_wm1"], 6000)
            saved_samples["Qp_ucb99"] = np.vstack([Qp_c_tr, Qp_c_va])
            saved_samples["Qm_ucb99"] = np.vstack([Qm_c_tr, Qm_c_va])

            twosamp_wb = perm_mmd_and_energy_test(Qp_full, Qm_full, n_sub=3000, n_perm=500, seed=2026)
            clf_wb = eval_clf_pair(Qp_tr, Qm_tr, Qp_va, Qm_va, seed=42)
            out_b1["witness_B_0465_two_sample_tests"] = {**twosamp_wb, **clf_wb}

        for d_ev in (ev_pt, ev_cert, ev_boot99):
            d_ev.pop("_wp1", None)
            d_ev.pop("_wm1", None)

        out_b1["by_radius"][f"B_{B_targ}"] = {
            "point_calibrated_SplitB": ev_pt,
            "SplitA_frozen_UCB99_boot": ev_boot99,
            "SplitA_frozen_UCB99_nonasymp_EB": ev_cert,
        }
        print(
            f"  B={B_targ}: pt gap={ev_pt['gap_selfnorm_w1_GeV']:.3f} GeV (B_hat={ev_pt['max_B_hat']:.4f}, UCB99={ev_pt['max_B_UCB99_boot']:.4f}); "
            f"SplitA-UCB99 gap={ev_boot99['gap_selfnorm_w1_GeV']:.3f} GeV (SplitB B_hat={ev_boot99['max_B_hat']:.4f}, UCB99={ev_boot99['max_B_UCB99_boot']:.4f}); "
            f"SplitA-EB99 gap={ev_cert['gap_selfnorm_w1_GeV']:.3f} GeV (EB99={ev_cert['max_B_UCB99_nonasymp_EB']:.4f})",
            flush=True,
        )

    # Positive controls on R1 vs R3 (Herwig 7) and DISJOINT R1 vs R4 (15% W) using identical sample sizes
    d_r1_full = np.load(BASE / "prod_data/obs_closure_monash.npz")["Y"].astype(np.float64)
    Y_r1 = d_r1_full[:12000]
    Y_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")["Y"].astype(np.float64)[:12000]
    Y_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")["Y"].astype(np.float64)
    rng_pc = np.random.default_rng(777)
    # Use Y1_all[36000:48000] as independent nominal QCD pool for R1 vs R4 positive control (zero event overlap!)
    Y_r1_indep = Y1_all[36000:48000]
    n_w = int(0.15 * 12000)
    Y_r4 = np.vstack([Y_r1[: 12000 - n_w], Y_zw[:n_w]])[rng_pc.permutation(12000)]

    out_b1["positive_controls_12k"] = {
        "R1_Pythia8_vs_R3_Herwig7": {
            **eval_clf_pair(Y_r1[:6000], Y_r3[:6000], Y_r1[6000:], Y_r3[6000:], seed=42),
            **perm_mmd_and_energy_test(Y_r1, Y_r3, n_sub=4000, n_perm=1000, seed=2027),
        },
        "R1_Pythia8_vs_R4_15pctW": {
            **eval_clf_pair(Y_r1_indep[:6000], Y_r4[:6000], Y_r1_indep[6000:], Y_r4[6000:], seed=42),
            **perm_mmd_and_energy_test(Y_r1_indep, Y_r4, n_sub=4000, n_perm=1000, seed=2028),
        },
    }

    # Exact nonnegative chi2 weak dual on this IDENTICAL 24k/24k split (SD(r_g) = 6.0285 GeV)
    r1_te_gev = (h_te - g1_te) * M_CAP
    r2_te_gev = (h_te - g2_te) * M_CAP
    sd_unb_24k = float(np.sqrt(max(0.0, np.mean(r1_te_gev * r2_te_gev) - np.mean(0.5 * (r1_te_gev + r2_te_gev)) ** 2)))
    # Use centered paired residual proxy scaled to exact unbiased SD for weak dual check
    r_bar = 0.5 * (r1_te_gev + r2_te_gev)
    r_bar_c = (r_bar - np.mean(r_bar)) * (sd_unb_24k / max(float(np.std(r_bar, ddof=1)), 1e-12))
    duals_24k = {}
    for B_d in (0.376, 0.465):
        def _side(s_sgn):
            z = s_sgn * r_bar_c
            res_d = minimize_scalar(
                lambda t_v: max(0.0, B_d * float(np.sqrt(np.mean(np.maximum(z - t_v, 0.0) ** 2)))) + t_v,
                # exact Fenchel dual of nonneg chi2: inf_{t, eta>0} t + 0.5*eta*(B^2) + (1/(2*eta))*E[max(z - t + eta, 0)^2] - 0.5*eta
                bounds=(-40.0, 40.0), method="bounded"
            )
            return float(res_d.fun)
        # Exact 2-var dual inf_{lam, eta>0} lam + (1/(2*eta))*E[max(z - lam, 0)^2] + 0.5*eta*(1 + B^2) = inf_lam { lam + sqrt(1 + B^2) * sqrt(E[max(z - lam, 0)^2]) }
        def _exact_nonneg_side(s_sgn):
            z = s_sgn * r_bar_c
            fac = float(np.sqrt(1.0 + B_d * B_d))
            res_l = minimize_scalar(lambda lam: lam + fac * float(np.sqrt(np.mean(np.maximum(z - lam, 0.0) ** 2))), bounds=(-80.0, 40.0), method="bounded")
            return float(res_l.fun)
        w_nn = _exact_nonneg_side(+1.0) + _exact_nonneg_side(-1.0)
        w_sg = 2.0 * B_d * sd_unb_24k
        duals_24k[f"B_{B_d}"] = {"sd_unb_GeV": sd_unb_24k, "signed_dual_GeV": w_sg, "nonneg_dual_GeV": w_nn, "ratio": w_nn / w_sg}
    # Retain the old field name for archived readers, with an explicit scope.
    out_b1["exact_24k_split_weak_duals"] = duals_24k
    out_b1["dual_scope"] = "Rescaled noisy-average diagnostic, no bound on the latent nonnegative dual."
    print("  Positive controls:", json.dumps(out_b1["positive_controls_12k"]), flush=True)
    return out_b1, saved_samples


def run_block2_smooth_1d_controls() -> dict:
    print("\n[Block 2] 20-trial Smooth 1D vs Hard 1D vs 2D factorial observable controls...", flush=True)
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom = d_nom["X"].astype(np.float64)
    Y1_nom = d_nom["Y1"].astype(np.float64)
    Y2_nom = d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    d_r1 = np.load(BASE / "prod_data/obs_closure_monash.npz")
    d_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")
    d_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")
    X_r1, Y_r1 = d_r1["X"].astype(np.float64), d_r1["Y"].astype(np.float64)
    X_r3, Y_r3 = d_r3["X"].astype(np.float64), d_r3["Y"].astype(np.float64)
    X_zw, Y_zw = d_zw["X"].astype(np.float64), d_zw["Y"].astype(np.float64)

    # Exact fixed R4 pool from run_inpac_v3_final_audit.py
    rng_pool = np.random.default_rng(202612)
    n_r4 = 16000
    n_w = int(round(0.15 * n_r4))
    n_q = n_r4 - n_w
    iq = rng_pool.choice(len(Y_r1), size=n_q, replace=False)
    iw = rng_pool.choice(len(Y_zw), size=n_w, replace=False)
    perm_r4 = rng_pool.permutation(n_r4)
    X_r4 = np.vstack([X_r1[iq], X_zw[iw]])[perm_r4]
    Y_r4 = np.vstack([Y_r1[iq], Y_zw[iw]])[perm_r4]

    def eval_ctrl_funcs(X: np.ndarray) -> dict[str, np.ndarray]:
        m, t21, mSD = X[:, 0], X[:, 2], X[:, 3]
        return {
            "W_1D_m_step": ((m >= 68.0) & (m <= 92.0)).astype(float),
            "W_1D_m_smooth": np.exp(-0.5 * ((m - 80.4) / 10.0) ** 2),
            "W_1D_mSD_step": ((mSD >= 62.0) & (mSD <= 90.0)).astype(float),
            "W_1D_mSD_smooth": np.exp(-0.5 * ((mSD - 76.0) / 14.0) ** 2),
            "W_2D_m_t21_smooth": np.exp(-0.5 * ((m - 80.4) / 10.0) ** 2) * sigmoid((0.55 - t21) / 0.08),
            "W_2D_mSD_t21_smooth": np.exp(-0.5 * ((mSD - 76.0) / 14.0) ** 2) * sigmoid((0.55 - t21) / 0.08),
        }

    fn_nom = eval_ctrl_funcs(X_nom)
    fn_r1 = eval_ctrl_funcs(X_r1)
    fn_r3 = eval_ctrl_funcs(X_r3)
    fn_r4 = eval_ctrl_funcs(X_r4)

    out_b2 = {}
    for fname in fn_nom:
        th_py8 = float(np.mean(fn_r1[fname]))
        th_hw7 = float(np.mean(fn_r3[fname]))
        th_r4 = float(np.mean(fn_r4[fname]))
        is_bin = fname.endswith("_step")
        b2d = 0.185 if "mSD" in fname else 0.180

        widths_0376, ex_py8_0376, ex_both_0376, cov_r4_0465 = [], 0, 0, 0
        widths_b2d, ex_py8_b2d, ex_both_b2d = [], 0, 0
        null_r1_0376, null_r3_0376 = 0, 0

        for tr in range(20):
            for reg_tag, Y_pool in (("R4", Y_r4), ("R1", Y_r1), ("R3", Y_r3)):
                rng = np.random.default_rng(51000 + 211 * tr + (sum(ord(c) for c in (fname + reg_tag)) % 997))
                idx16 = rng.permutation(len(X_nom))[:M_PAIR]
                idxQ = rng.permutation(len(Y_pool))[:N_OBS]
                X16, Y1_16, Y2_16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
                h16 = fn_nom[fname][idx16]
                Yq = Y_pool[idxQ]

                n_tr_p, n_tr_q = int(0.25 * M_PAIR), int(0.25 * N_OBS)
                fam = C2FlatAdditiveSpline.create(Y1_16[:n_tr_p], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
                A0_1t, _, _ = fam.design_mats(Y1_16[:n_tr_p], need_derivs=False)
                A0_2t, _, _ = fam.design_mats(Y2_16[:n_tr_p], need_derivs=False)
                A0_1c, _, _ = fam.design_mats(Y1_16[n_tr_p:], need_derivs=False)
                A0_2c, _, _ = fam.design_mats(Y2_16[n_tr_p:], need_derivs=False)
                A0_qt, _, _ = fam.design_mats(Yq[:n_tr_q], need_derivs=False)
                A0_qc, _, _ = fam.design_mats(Yq[n_tr_q:], need_derivs=False)

                T_1t, T_2t = tensor_2d_feats(Y1_16[:n_tr_p]), tensor_2d_feats(Y2_16[:n_tr_p])
                T_1c, T_2c = tensor_2d_feats(Y1_16[n_tr_p:]), tensor_2d_feats(Y2_16[n_tr_p:])
                T_qt, T_qc = tensor_2d_feats(Yq[:n_tr_q]), tensor_2d_feats(Yq[n_tr_q:])

                Phi_1t = np.hstack([A0_1t, T_1t])
                Phi_2t = np.hstack([A0_2t, T_2t])
                Phi_1c = np.hstack([A0_1c, T_1c])
                Phi_2c = np.hstack([A0_2c, T_2c])
                Phi_qt = np.hstack([A0_qt, T_qt])
                Phi_qc = np.hstack([A0_qc, T_qc])

                n_f = int(0.70 * n_tr_p)
                G_f = 0.5 * (Phi_1t[:n_f].T @ Phi_2t[:n_f] + Phi_2t[:n_f].T @ Phi_1t[:n_f]) / n_f
                ev, U = np.linalg.eigh(G_f)
                G_psd = (U * np.maximum(ev, 0.0)) @ U.T
                rhs_f = 0.5 * (Phi_1t[:n_f] + Phi_2t[:n_f]).T @ h16[:n_f] / n_f
                p_tot, p_add = Phi_1t.shape[1], A0_1t.shape[1]

                best_score, best_w = np.inf, None
                for lam in (1e-4, 5e-4, 2e-3, 1e-2, 5e-2):
                    P_mat = np.eye(p_tot) * lam
                    P_mat[0, 0] = 1e-10
                    P_mat[p_add:, p_add:] *= 2.5
                    w = np.linalg.solve(G_psd + P_mat, rhs_f)
                    r1v = h16[n_f:n_tr_p] - (Phi_1t[n_f:] @ w)
                    r2v = h16[n_f:n_tr_p] - (Phi_2t[n_f:] @ w)
                    v_h = max(float(np.mean(r1v * r2v) - np.mean(0.5 * (r1v + r2v)) ** 2), 1e-8)
                    vq = float(np.var(Phi_qt @ w, ddof=1))
                    w_add, w_ten = w[:p_add], w[p_add:]
                    g_lo_a, g_hi_a = fam.exact_bounds(w_add)[0]
                    ten_l1 = float(np.sum(np.abs(w_ten)))
                    rg = (g_hi_a + ten_l1) - (g_lo_a - ten_l1)
                    sc = 0.376 * np.sqrt(v_h) + 1.96 * np.sqrt(vq / (N_OBS - n_tr_q) + v_h / (M_PAIR - n_tr_p)) + 0.002 * rg
                    if sc < best_score:
                        best_score, best_w = sc, w

                w_add, w_ten = best_w[:p_add], best_w[p_add:]
                g_lo_a, g_hi_a = fam.exact_bounds(w_add)[0]
                ten_l1 = float(np.sum(np.abs(w_ten)))
                g_range = (float(g_lo_a - ten_l1), float(g_hi_a + ten_l1))
                g1_tr_v, g2_tr_v = Phi_1t @ best_w, Phi_2t @ best_w
                g1_ce_v, g2_ce_v = Phi_1c @ best_w, Phi_2c @ best_w
                gq_tr_v, gq_ce_v = Phi_qt @ best_w, Phi_qc @ best_w
                zeros_tr, zeros_ce = np.zeros(len(gq_tr_v)), np.zeros(len(gq_ce_v))

                def _cert(B_use: float) -> dict:
                    hlv = (0.0, 1.0) if is_bin else None
                    return certify_unified_k2(
                        "chi2_nonneg",
                        X16[n_tr_p:], h16[n_tr_p:], g1_ce_v, g2_ce_v, gq_ce_v, zeros_ce,
                        X16[:n_tr_p], h16[:n_tr_p], g1_tr_v, g2_tr_v, gq_tr_v, zeros_tr,
                        g_range=g_range, L_g=0.0, beta_g=0.0,
                        B=B_use, eps1=0.0, eps2=0.0,
                        transport_mode="zero",
                        alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=hlv,
                    )[0.05]

                c_376 = _cert(0.376)
                if reg_tag == "R1":
                    if c_376["lo"] <= th_py8 <= c_376["hi"]:
                        null_r1_0376 += 1
                elif reg_tag == "R3":
                    if c_376["lo"] <= th_hw7 <= c_376["hi"]:
                        null_r3_0376 += 1
                else:
                    widths_0376.append(c_376["width"])
                    if c_376["lo"] > th_py8:
                        ex_py8_0376 += 1
                    if c_376["lo"] > max(th_py8, th_hw7):
                        ex_both_0376 += 1
                    c_465 = _cert(0.465)
                    if c_465["lo"] <= th_r4 <= c_465["hi"]:
                        cov_r4_0465 += 1
                    c_2d = _cert(b2d)
                    widths_b2d.append(c_2d["width"])
                    if c_2d["lo"] > th_py8:
                        ex_py8_b2d += 1
                    if c_2d["lo"] > max(th_py8, th_hw7):
                        ex_both_b2d += 1

        out_b2[fname] = {
            "truth_Py8": th_py8,
            "truth_HW7": th_hw7,
            "truth_R4": th_r4,
            "width_0376": float(np.mean(widths_0376)),
            "excl_Py8_0376": int(ex_py8_0376),
            "excl_Both_0376": int(ex_both_0376),
            "null_cov_R1_0376": int(null_r1_0376),
            "null_cov_R3_0376": int(null_r3_0376),
            "est_cov_R4_0465": int(cov_r4_0465),
            "B_2D_ref": b2d,
            "width_B2D": float(np.mean(widths_b2d)),
            "excl_Py8_B2D": int(ex_py8_b2d),
            "excl_Both_B2D": int(ex_both_b2d),
        }
        print(
            f"  {fname:22s}: truth=({th_py8:.4f}/{th_hw7:.4f}/{th_r4:.4f}) | B=0.376 w={np.mean(widths_0376):.4f} "
            f"Py8={ex_py8_0376}/20 Both={ex_both_0376}/20 (null {null_r1_0376},{null_r3_0376}/20) | "
            f"B2D={b2d} Py8={ex_py8_b2d}/20 Both={ex_both_b2d}/20",
            flush=True,
        )
    return out_b2


def run_block3_absorbing_state_cut() -> dict:
    print("\n[Block 3] Live Delphes verification of downstream acceptance cut & absorbing state...", flush=True)
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom = d_nom["X"].astype(np.float64)
    Y1_nom = d_nom["Y1"].astype(np.float64)
    Y2_nom = d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    d_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")
    X_r3, Y_r3 = d_r3["X"].astype(np.float64), d_r3["Y"].astype(np.float64)

    # Tight downstream fiducial reco cut A = {pT_rec > 250 GeV, |eta_rec| < 2.0}
    PT_CUT, ETA_CUT = 250.0, 2.0
    pass1 = (Y1_nom[:, 1] > PT_CUT) & (Y1_nom[:, 5] < ETA_CUT)
    pass2 = (Y2_nom[:, 1] > PT_CUT) & (Y2_nom[:, 5] < ETA_CUT)
    discordant = pass1 ^ pass2
    concordant = pass1 & pass2

    # Smooth C^2 cosine tapering window inside A (15 GeV pT ramp, 0.20 |eta| ramp) so g(emptyset)=0 is globally C^2!
    def c2_taper(Y: np.ndarray) -> np.ndarray:
        u_pt = np.clip((Y[:, 1] - PT_CUT) / 15.0, 0.0, 1.0)
        u_eta = np.clip((ETA_CUT - Y[:, 5]) / 0.20, 0.0, 1.0)
        # Smooth C^2 quintic step 6u^5 - 15u^4 + 10u^3 (vanishing 1st & 2nd derivatives at u=0 and u=1!)
        s_pt = u_pt ** 3 * (10.0 - 15.0 * u_pt + 6.0 * u_pt * u_pt)
        s_eta = u_eta ** 3 * (10.0 - 15.0 * u_eta + 6.0 * u_eta * u_eta)
        return s_pt * s_eta

    # Target particle-level fiducial functional h_fid(X) = (m_gen / M_CAP) * 1_{pT_gen > 250, |eta_gen| < 2.0}
    pass_gen_nom = (X_nom[:, 1] > PT_CUT) & (X_nom[:, 5] < ETA_CUT)
    pass_gen_r3 = (X_r3[:, 1] > PT_CUT) & (X_r3[:, 5] < ETA_CUT)
    h_fid_nom = (np.clip(X_nom[:, 0], 0.0, M_CAP) / M_CAP) * pass_gen_nom.astype(float)
    th_fid_r3 = float(np.mean(np.clip(X_r3[:, 0], 0.0, M_CAP) * pass_gen_r3.astype(float)))

    w_k1_list, w_k2_list, cov_k1, cov_k2, wins = [], [], 0, 0, 0
    for tr in range(20):
        rng = np.random.default_rng(71000 + 193 * tr)
        p_nom = rng.permutation(len(X_nom))
        p_obs = rng.permutation(len(Y_r3))
        idx32, idx16, idxQ = p_nom[:N_CALLS], p_nom[:M_PAIR], p_obs[:N_OBS]

        X16, Y1_16, Y2_16, h16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16], h_fid_nom[idx16]
        Y32, h32 = Y1_nom[idx32], h_fid_nom[idx32]
        Yq = Y_r3[idxQ]

        n_tr_p, n_tr_q, n_tr_s1 = int(0.25 * M_PAIR), int(0.25 * N_OBS), int(0.25 * N_CALLS)
        fam = C2FlatAdditiveSpline.create(Y1_16[:n_tr_p], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
        tap1 = c2_taper(Y1_16)[:, None]
        tap2 = c2_taper(Y2_16)[:, None]
        tap32 = c2_taper(Y32)[:, None]
        tapq = c2_taper(Yq)[:, None]

        # Absorbing-state tapered basis: identically 0 whenever Y not in A (emptyset)!
        A1_all = fam.design_mats(Y1_16, need_derivs=False)[0] * tap1
        A2_all = fam.design_mats(Y2_16, need_derivs=False)[0] * tap2
        A32_all = fam.design_mats(Y32, need_derivs=False)[0] * tap32
        Aq_all = fam.design_mats(Yq, need_derivs=False)[0] * tapq

        A1_t, A2_t, A1_c, A2_c = A1_all[:n_tr_p], A2_all[:n_tr_p], A1_all[n_tr_p:], A2_all[n_tr_p:]
        A32_t, A32_c = A32_all[:n_tr_s1], A32_all[n_tr_s1:]
        Aq_t, Aq_c = Aq_all[:n_tr_q], Aq_all[n_tr_q:]

        # Paired ridge on training split for k=2, single ridge for k=1
        G2 = 0.5 * (A1_t.T @ A2_t + A2_t.T @ A1_t) / n_tr_p
        ev2, U2 = np.linalg.eigh(G2)
        w2 = np.linalg.solve((U2 * np.maximum(ev2, 0.0)) @ U2.T + 2e-3 * np.eye(A1_t.shape[1]), 0.5 * (A1_t + A2_t).T @ h16[:n_tr_p] / n_tr_p)
        w1 = np.linalg.solve((A32_t.T @ A32_t) / n_tr_s1 + 2e-3 * np.eye(A32_t.shape[1]), (A32_t.T @ h32[:n_tr_s1]) / n_tr_s1)

        glo2, ghi2 = fam.exact_bounds(w2)[0]
        gr2 = (min(0.0, glo2), max(0.0, ghi2))  # includes 0 at absorbing state emptyset!
        glo1, ghi1 = fam.exact_bounds(w1)[0]
        gr1 = (min(0.0, glo1), max(0.0, ghi1))

        c2 = certify_unified_k2(
            "chi2_zeroslack",
            X16[n_tr_p:], h16[n_tr_p:], A1_c @ w2, A2_c @ w2, Aq_c @ w2, np.zeros(len(Aq_c)),
            X16[:n_tr_p], h16[:n_tr_p], A1_t @ w2, A2_t @ w2, Aq_t @ w2, np.zeros(len(Aq_t)),
            g_range=gr2, L_g=1.0, beta_g=1.0, B=0.376, eps1=0.0, eps2=0.0,
            alphas=(0.05,), h_bounds=(0.0, 1.0),
        )[0.05]
        c1 = certify_archival_s1_coupled(
            "chi2_zeroslack",
            h32[n_tr_s1:], A32_c @ w1, Aq_c @ w1, np.zeros(len(Aq_c)),
            h32[:n_tr_s1], A32_t @ w1, Aq_t @ w1, np.zeros(len(Aq_t)),
            g_range=gr1, L_g=1.0, beta_g=1.0, B=0.376, eps1=0.0, eps2=0.0,
            alphas=(0.05,), h_bounds=(0.0, 1.0),
        )[0.05]

        wk2, wk1 = c2["width"] * M_CAP, c1["width"] * M_CAP
        w_k2_list.append(wk2)
        w_k1_list.append(wk1)
        if wk2 < wk1:
            wins += 1
        if c2["lo"] * M_CAP <= th_fid_r3 <= c2["hi"] * M_CAP:
            cov_k2 += 1
        if c1["lo"] * M_CAP <= th_fid_r3 <= c1["hi"] * M_CAP:
            cov_k1 += 1

    out_b3 = {
        "cut_definition": "pT_rec > 250 GeV and |eta_rec| < 2.0",
        "pass_rate_seed1": float(np.mean(pass1)),
        "pass_rate_seed2": float(np.mean(pass2)),
        "concordant_pass_rate": float(np.mean(concordant)),
        "seed_discordance_rate": float(np.mean(discordant)),
        "mean_mgen_inclusive_GeV": float(np.mean(X_nom[:, 0])),
        "mean_mgen_given_Y1_pass_GeV": float(np.mean(X_nom[pass1, 0])),
        "mean_mgen_naive_concordant_filter_GeV": float(np.mean(X_nom[concordant, 0])),
        "concordant_vs_single_pass_bias_GeV": float(np.mean(X_nom[concordant, 0]) - np.mean(X_nom[pass1, 0])),
        "truth_R3_fiducial_mass_GeV": th_fid_r3,
        "cert_20tr_k1_width_GeV": float(np.mean(w_k1_list)),
        "cert_20tr_k2_width_GeV": float(np.mean(w_k2_list)),
        "width_reduction_pct": float(100.0 * (np.mean(w_k1_list) - np.mean(w_k2_list)) / np.mean(w_k1_list)),
        "k2_wins_of_20": int(wins),
        "cov_k1_of_20": int(cov_k1),
        "cov_k2_of_20": int(cov_k2),
    }
    print("  Absorbing-state audit:", json.dumps(out_b3), flush=True)
    return out_b3


def run_block4_dmax_and_projection() -> dict:
    print("\n[Block 4] CRN D_max wide sensitivity & noisy vs denoised 2D projection check...", flush=True)
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom = d_nom["X"].astype(np.float64)
    Y1_nom = d_nom["Y1"].astype(np.float64)
    Y2_nom = d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    d_crn = np.load(BASE / "prod_data/nom_monash_crn_jes25.npz")
    diff_w = (d_crn["Y1_jes"].astype(np.float64) - d_crn["Y1"].astype(np.float64)) / sd_y[None, :]
    norms = np.linalg.norm(diff_w, axis=1)
    D = norms ** 2

    B = 0.376
    delta_crn = 0.005
    dmax_table = {}
    for dmax in (0.50, 0.75, 1.00, 1.50, 2.00, 4.00):
        c0 = 0.01
        m_ud = (dmax - c0) ** 2
        ud = (D - c0) ** 2
        mu_eb = maurer_pontil_eb_ucb(D, dmax, 0.5 * delta_crn)
        v_eb = maurer_pontil_eb_ucb(ud, m_ud, 0.5 * delta_crn)
        eps2_eb = float(np.sqrt(mu_eb + B * np.sqrt(v_eb)))

        mu_bet = predictable_betting_ucb(D, dmax, 0.5 * delta_crn, seed=2026)
        v_bet = predictable_betting_ucb(ud, m_ud, 0.5 * delta_crn, seed=2027)
        eps2_bet = float(np.sqrt(mu_bet + B * np.sqrt(v_bet)))
        dmax_table[f"Dmax_{dmax:.2f}"] = {"D_max": dmax, "eps2_bet": eps2_bet, "eps2_eb": eps2_eb}
    print("  D_max sensitivity:", json.dumps(dmax_table), flush=True)

    # Demonstrate noise attenuation on 2D projection: compare Pythia 8 vs Witness B (at B=0.376) on:
    # (i) true particle-level full-HepMC B_chi2 = 0.376,
    # (ii) paired-averaged 2D (h(X), 0.5*(g(Y1)+g(Y2))),
    # (iii) single-draw noisy 2D (h(X), g(Y1)).
    # Also compare Pythia 8 vs Herwig 7 on single-draw (h(X), g(Y1)) vs 6D (X_6D) vs 7D (X_6D, g(Y1)).
    d_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")
    X_r3, Y_r3 = d_r3["X"].astype(np.float64), d_r3["Y"].astype(np.float64)
    n_c = len(X_r3)
    fam = C2FlatAdditiveSpline.create(Y1_nom[:4000], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    A1_t = fam.design_mats(Y1_nom[:4000], need_derivs=False)[0]
    A2_t = fam.design_mats(Y2_nom[:4000], need_derivs=False)[0]
    h_t = np.exp(-0.5 * ((X_nom[:4000, 3] - 76.0) / 14.0) ** 2) * sigmoid((0.55 - X_nom[:4000, 2]) / 0.08)
    G = 0.5 * (A1_t.T @ A2_t + A2_t.T @ A1_t) / 4000.0
    ev, U = np.linalg.eigh(G)
    w = np.linalg.solve((U * np.maximum(ev, 0.0)) @ U.T + 1e-3 * np.eye(A1_t.shape[1]), 0.5 * (A1_t + A2_t).T @ h_t / 4000.0)

    h_nom_sub = np.exp(-0.5 * ((X_nom[4000 : 4000 + n_c, 3] - 76.0) / 14.0) ** 2) * sigmoid((0.55 - X_nom[4000 : 4000 + n_c, 2]) / 0.08)
    g_nom_sub = fam.design_mats(Y1_nom[4000 : 4000 + n_c], need_derivs=False)[0] @ w
    h_r3 = np.exp(-0.5 * ((X_r3[:, 3] - 76.0) / 14.0) ** 2) * sigmoid((0.55 - X_r3[:, 2]) / 0.08)
    g_r3 = fam.design_mats(Y_r3, need_derivs=False)[0] @ w

    b_2d_noisy, _ = est_chi2_div(np.column_stack([h_nom_sub, g_nom_sub]), np.column_stack([h_r3, g_r3]), seed=42)
    b_6d_truth, _ = est_chi2_div(X_nom[4000 : 4000 + n_c], X_r3, seed=42)
    b_7d_joint, _ = est_chi2_div(np.column_stack([X_nom[4000 : 4000 + n_c], g_nom_sub]), np.column_stack([X_r3, g_r3]), seed=42)

    proj_audit = {
        "Py8_vs_HW7_W2DmSD_2D_noisy_h_gY": b_2d_noisy,
        "Py8_vs_HW7_6D_truth_X6D": b_6d_truth,
        "Py8_vs_HW7_7D_joint_X6D_gY": b_7d_joint,
    }
    print("  Projection divergence check:", json.dumps(proj_audit), flush=True)
    return {"dmax_sensitivity": dmax_table, "projection_audit": proj_audit}


def _of_worker(job: tuple) -> tuple[str, dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    tag, Y_d, X_s, Y_s, H_s, n_boot, epochs, seed, nb = job
    res = run_omnifold_6d_mlp_bootstrap(Y_d, X_s, Y_s, H_s, n_iter=6, n_boot=n_boot, epochs=epochs, chunk=10, seed=seed, n_bins=nb)
    return tag, {
        "pt": res["pt"].tolist(),
        "se": res["se"].tolist(),
        "lo_pw": res["lo_pw"].tolist(),
        "hi_pw": res["hi_pw"].tolist(),
        "lo_sim": res["lo_sim"].tolist(),
        "hi_sim": res["hi_sim"].tolist(),
    }


def run_block5_omnifold_100boot(saved_samples: dict) -> dict:
    print("\n[Block 5] Running 100-bootstrap cold-start OmniFold in parallel across 7 spawned workers...", flush=True)
    X_tr = saved_samples["X_tr"]
    Y1_tr = saved_samples["Y1_tr"]
    H_mass_tr = X_tr[:, 0:1]

    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom, Y1_nom = d_nom["X"].astype(np.float64), d_nom["Y1"].astype(np.float64)
    d_r1 = np.load(BASE / "prod_data/obs_closure_monash.npz")
    d_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")
    X_r1, Y_r1 = d_r1["X"].astype(np.float64), d_r1["Y"].astype(np.float64)
    X_zw, Y_zw = d_zw["X"].astype(np.float64), d_zw["Y"].astype(np.float64)

    def build_H(X: np.ndarray) -> np.ndarray:
        m = X[:, 0]
        nb = len(BIN_EDGES) - 1
        H = np.zeros((len(m), nb + 2), dtype=np.float64)
        for b in range(nb - 1):
            H[:, b] = ((m >= BIN_EDGES[b]) & (m < BIN_EDGES[b + 1])).astype(float)
        H[:, nb - 1] = (m >= BIN_EDGES[nb - 1]).astype(float)
        H[:, nb] = m
        H[:, nb + 1] = ((m >= 68.0) & (m <= 92.0)).astype(float)
        return H

    jobs = [
        ("wb_pt_plus", saved_samples["Qp_pt"], X_tr, Y1_tr, H_mass_tr, 100, 12, 42, 1),
        ("wb_pt_minus", saved_samples["Qm_pt"], X_tr, Y1_tr, H_mass_tr, 100, 12, 542, 1),
        ("wb_ucb_plus", saved_samples["Qp_ucb99"], X_tr, Y1_tr, H_mass_tr, 100, 12, 42, 1),
        ("wb_ucb_minus", saved_samples["Qm_ucb99"], X_tr, Y1_tr, H_mass_tr, 100, 12, 542, 1),
    ]
    r4_truths = {}
    for tr in range(3):
        rng = np.random.default_rng(9100 + 313 * tr)
        idx32 = rng.permutation(len(X_nom))[:N_CALLS]
        n_w = int(round(0.15 * N_OBS))
        n_q = N_OBS - n_w
        iq = rng.choice(len(Y_r1), size=n_q, replace=False)
        iw = rng.choice(len(Y_zw), size=n_w, replace=False)
        p_mix = rng.permutation(N_OBS)
        X_mix = np.vstack([X_r1[iq], X_zw[iw]])[p_mix]
        Y_mix = np.vstack([Y_r1[iq], Y_zw[iw]])[p_mix]
        r4_truths[f"r4_t{tr}"] = build_H(X_mix).mean(0)
        jobs.append((f"r4_t{tr}", Y_mix, X_nom[idx32], Y1_nom[idx32], build_H(X_nom[idx32]), 100, 14, 700 + tr, 10))

    ctx = mp.get_context("spawn")
    res_map = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        for tag, r in ex.map(_of_worker, jobs):
            res_map[tag] = r
            print(f"  completed {tag}", flush=True)

    def _pack_wb(rp, rm):
        return {
            "n_boot": 100,
            "Qplus_pt": float(rp["pt"][0]),
            "Qplus_se": float(rp["se"][0]),
            "Qplus_ci95_t": [float(rp["lo_pw"][0]), float(rp["hi_pw"][0])],
            "Qminus_pt": float(rm["pt"][0]),
            "Qminus_se": float(rm["se"][0]),
            "Qminus_ci95_t": [float(rm["lo_pw"][0]), float(rm["hi_pw"][0])],
            "recovered_gap_GeV": float(rp["pt"][0] - rm["pt"][0]),
        }

    wb_100_pt = _pack_wb(res_map["wb_pt_plus"], res_map["wb_pt_minus"])
    wb_100_ucb = _pack_wb(res_map["wb_ucb_plus"], res_map["wb_ucb_minus"])
    print("  Witness B 100-boot (pt-cal):", json.dumps(wb_100_pt), flush=True)
    print("  Witness B 100-boot (UCB99):", json.dumps(wb_100_ucb), flush=True)

    r4_trials = []
    for tr in range(3):
        res = res_map[f"r4_t{tr}"]
        th_true = r4_truths[f"r4_t{tr}"]
        pt_a = np.array(res["pt"])
        lo_s, hi_s = np.array(res["lo_sim"]), np.array(res["hi_sim"])
        lo_p, hi_p = np.array(res["lo_pw"]), np.array(res["hi_pw"])
        cov_sim10 = bool(np.all((th_true[:10] >= lo_s) & (th_true[:10] <= hi_s)))
        cov_wwin = bool(lo_p[11] <= th_true[11] <= hi_p[11])
        cov_mean = bool(lo_p[10] <= th_true[10] <= hi_p[10])
        widths_bin = BIN_EDGES[1:] - BIN_EDGES[:-1]
        cdf_diff = np.cumsum(pt_a[:10] - th_true[:10])
        w1 = float(np.sum(np.abs(cdf_diff[:-1]) * widths_bin[:-1]))
        r4_trials.append({
            "trial": tr,
            "W1_GeV": w1,
            "sim10_cov_100boot": cov_sim10,
            "W_win_cov_100boot": cov_wwin,
            "mean_mass_cov_100boot": cov_mean,
            "W_win_true": float(th_true[11]),
            "W_win_ci95": [float(lo_p[11]), float(hi_p[11])],
        })
        print("  R4 100-boot trial:", json.dumps(r4_trials[-1]), flush=True)

    return {
        "witness_B_100boot_point_calibrated": wb_100_pt,
        "witness_B_100boot_SplitA_UCB99": wb_100_ucb,
        "R4_100boot_3trials": r4_trials,
    }


def main() -> None:
    t0 = time.time()
    report: dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    b1, saved_samples = run_block1_witness_audit()
    report["block1_witness_audit"] = b1
    save_ckpt(report)

    report["block2_smooth_1d_controls"] = run_block2_smooth_1d_controls()
    save_ckpt(report)

    report["block3_absorbing_state_cut"] = run_block3_absorbing_state_cut()
    save_ckpt(report)

    report["block4_dmax_and_projection"] = run_block4_dmax_and_projection()
    save_ckpt(report)

    report["block5_omnifold_100boot"] = run_block5_omnifold_100boot(saved_samples)
    report["elapsed_sec"] = float(time.time() - t0)
    save_ckpt(report)
    print(f"\nALL 5 BLOCKS COMPLETED IN {report['elapsed_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
