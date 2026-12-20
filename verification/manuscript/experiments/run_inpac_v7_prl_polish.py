# -*- coding: utf-8 -*-
"""PRL V7 Polish Closure Benchmarks (zero re-simulation, ~2 min on 8 cores):
  - Block A (A2): Simultaneous B-sensitivity frontier (B in [0.20, 1.00]) with ZERO extra
                  union bound (single-anchor and 3-anchor intersection via Theorem S2.7)
                  across Run-2 R4 (15% W) + R1/R3 null coverage for mean_mass, mean_mSD,
                  W_2D_smooth, and h_2D (both chi^2 and LQM-KL frontiers).
  - Block B (A4): HL-LHC Phase-II PUPPI CRN D_max in {0.50, 1.00, 2.00, 4.00} sensitivity
                  on R5 (+2.5% JES) across <mu> in {0, 60, 140, 200} (20 trials each).
  - Block C (A3): Tuned/regularized 6D OmniFold controls (validation early-stopping,
                  wider [128,128] MLP, n_iter=3/4/6, and HistGradientBoostingClassifier
                  tree-based 6D OmniFold) on R4 (5 trials + 20-boot simultaneous coverage)
                  AND directly on the 4.61 GeV Witness B counterexample.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import t as sp_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import RBFSampler

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parent
BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
DATA_DIR = BASE / "prod_data"
HDIR = BASE / "hllhc_pu"
PDIR = HDIR / "prod_data"
OUT_JSON = BASE / "results_real_cpp_k2" / "real_cpp_v7_prl_polish.json"
for _p in (_REPO_ROOT / "src", _EXP_DIR, BASE, HDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    _build_obs_score,
    _eval_kl_scores,
    _prepare_proposal_and_bounds,
    _tune_coupled_bet_general,
    certify_archival_s1_coupled,
    certify_unified_k2,
    kl_psi,
    w1_binned,
)
from run_inpac_profli_closure import BIN_EDGES, eval_H
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs

B_GRID = [0.20, 0.25, 0.30, 0.376, 0.465, 0.60, 0.80, 1.00]
B_ANC_3 = [0.24, 0.42, 0.80]

_G = {}


def _init_worker_a(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _G.update(payload)


# ===========================================================================
# Helper: Frozen Simultaneous Frontier Evaluators (chi2_zeroslack & LQM-KL)
# ===========================================================================
def _fit_frozen_chi2_stream_k2(
    h_tr, g1_tr, g2_tr, gq_tr, gsq_tr,
    h_ce, g1_ce, g2_ce, gq_ce, gsq_ce,
    g_range, L_g, beta_g, B_anchor, delta, h_bounds=(0.0, 1.0)
):
    """Freeze ONE (a, b, c_S, c_Q) per sign at B_anchor; returns U_bet & a so
    for ANY B >= 0 simultaneously: s*theta(P) <= B^2/(4*a) + U_bet."""
    m, nQ = len(h_ce), len(gq_ce)
    g_lo, g_hi = g_range
    h_lo, h_hi = h_bounds
    out = {}
    for sname, s in (("upper", 1.0), ("lower", -1.0)):
        G_obs_tr, M_Gs, det_c = _build_obs_score(gq_tr, gsq_tr, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        G_obs_ce, _, _ = _build_obs_score(gq_ce, gsq_ce, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        R1_tr, R2_tr = s * (h_tr - g1_tr), s * (h_tr - g2_tr)
        R1_ce, R2_ce = s * (h_ce - g1_ce), s * (h_ce - g2_ce)
        R_min = (h_lo - g_hi) if s > 0 else (-h_hi + g_lo)
        R_max = (h_hi - g_lo) if s > 0 else (-h_lo + g_hi)
        mu_tr = float(np.clip(0.5 * np.mean(R1_tr + R2_tr), R_min, R_max))
        H_R = max(R_max - mu_tr, mu_tr - R_min)
        v_tr = max(float(np.mean((R1_tr - mu_tr) * (R2_tr - mu_tr))), 1e-5)
        a0 = B_anchor / (2.0 * np.sqrt(v_tr))
        best_pred, best_cfg = np.inf, None
        for mult in (0.5, 0.75, 1.0, 1.35, 1.8):
            a = max(1e-4, a0 * mult)
            S_tr = 0.5 * (R1_tr + R2_tr) + a * (R1_tr - mu_tr) * (R2_tr - mu_tr)
            M_S = R_max + a * (H_R ** 2)
            b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
            pred = det_c + (B_anchor * B_anchor) / (4.0 * a) + pe
            if pred < best_pred:
                best_pred, best_cfg = pred, (a, b, c_S_s, c_Q, M_S)
        a, b, c_S, c_Q, M_S = best_cfg
        D = m * b
        S_ce = 0.5 * (R1_ce + R2_ce) + a * (R1_ce - mu_tr) * (R2_ce - mu_tr)
        assert np.all(S_ce <= M_S + 1e-10)
        fac_S = 1.0 + b * (c_S - S_ce)
        fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
        assert np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)
        u_bet = c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
        out[sname] = (float(a), float(u_bet))
    return out


def _fit_frozen_chi2_stream_k1(
    h_tr, g_tr, gq_tr, gsq_tr,
    h_ce, g_ce, gq_ce, gsq_ce,
    g_range, L_g, beta_g, B_anchor, delta, h_bounds=(0.0, 1.0)
):
    m, nQ = len(h_ce), len(gq_ce)
    g_lo, g_hi = g_range
    h_lo, h_hi = h_bounds
    out = {}
    for sname, s in (("upper", 1.0), ("lower", -1.0)):
        G_obs_tr, M_Gs, det_c = _build_obs_score(gq_tr, gsq_tr, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        G_obs_ce, _, _ = _build_obs_score(gq_ce, gsq_ce, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        R_tr, R_ce = s * (h_tr - g_tr), s * (h_ce - g_ce)
        R_min = (h_lo - g_hi) if s > 0 else (-h_hi + g_lo)
        R_max = (h_hi - g_lo) if s > 0 else (-h_lo + g_hi)
        mu_tr = float(np.clip(np.mean(R_tr), R_min, R_max))
        H_R = max(R_max - mu_tr, mu_tr - R_min)
        v_tr = max(float(np.var(R_tr, ddof=1)), 1e-6)
        a0 = B_anchor / (2.0 * np.sqrt(v_tr))
        best_p, best_cfg = np.inf, None
        for mult in (0.5, 0.75, 1.0, 1.35, 1.8):
            a = max(1e-4, a0 * mult)
            S_tr = R_tr + a * ((R_tr - mu_tr) ** 2)
            M_S = R_max + a * (H_R ** 2)
            b, c_S, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
            pred = det_c + (B_anchor * B_anchor) / (4.0 * a) + pe
            if pred < best_p:
                best_p, best_cfg = pred, (a, b, c_S, c_Q, M_S)
        a, b, c_S, c_Q, M_S = best_cfg
        D = m * b
        S_ce = R_ce + a * ((R_ce - mu_tr) ** 2)
        assert np.all(S_ce <= M_S + 1e-10)
        fac_S = 1.0 + b * (c_S - S_ce)
        fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
        assert np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)
        u_bet = c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
        out[sname] = (float(a), float(u_bet))
    return out


def _fit_frozen_kl_stream_k2(
    X_tr, h_tr, g1_tr, g2_tr, gq_tr, gsq_tr,
    X_ce, h_ce, g1_ce, g2_ce, gq_ce, gsq_ce,
    g_range, L_g, beta_g, B_anchor, delta, h_bounds=(0.0, 1.0)
):
    """Freeze ONE LQM-KL (t, eta, b, c_S, c_Q) per sign at B_kl = log(1 + B_anchor^2)
    (exact Jensen upper bound D_KL(P||P_0) <= log(1 + D_chi2(P||P_0))).
    For ANY B_kl >= 0 simultaneously: s*theta(P) <= t + eta*(B_kl - 1) + u_bet."""
    m, nQ = len(h_ce), len(gq_ce)
    g_lo, g_hi = g_range
    h_tv, g1_tv, g2_tv, mh_tv, mh_ce, m_bounds_by_h, prop_mse_tv = _prepare_proposal_and_bounds(
        X_tr, h_tr, g1_tr, g2_tr, X_ce, h_ce, g_lo, g_hi, None
    )
    B_kl_anc = float(np.log(1.0 + B_anchor ** 2))
    out = {}
    for sname, s in (("upper", 1.0), ("lower", -1.0)):
        G_obs_tr, M_Gs, det_c = _build_obs_score(gq_tr, gsq_tr, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        G_obs_ce, _, _ = _build_obs_score(gq_ce, gsq_ce, g_range, L_g, beta_g, s, 0.0, 0.0, "zero", 0.0)
        rh_tv = s * (h_tv - mh_tv)
        rm = float(np.max(rh_tv))
        best_pred, best_cfg = np.inf, None
        for eta in np.geomspace(0.10, 12.0, 24):
            eta = float(eta)
            t = rm + eta * float(np.log(np.mean(np.exp((rh_tv - rm) / eta))))
            z_max_all = ((h_bounds[1] - g_lo) if s > 0 else (-h_bounds[0] + g_hi)) - t
            if z_max_all / eta > 10.0 and best_cfg is not None:
                continue
            if z_max_all / eta > 14.0:
                continue
            S_tv, psi_tv, L_tv, M_S = _eval_kl_scores(
                h_tv, mh_tv, g1_tv, g2_tv, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta
            )
            mu_psi = float(np.mean(psi_tv))
            lqm_bias = 0.5 * float(np.mean(L_tv)) * prop_mse_tv
            obs_diff = float(np.mean(S_tv)) - mu_psi
            se_diff = float(np.std(S_tv - psi_tv, ddof=1)) / np.sqrt(max(len(S_tv), 1))
            c_S_raw = mu_psi + (max(lqm_bias, obs_diff - 0.5 * se_diff) if obs_diff > 0.0 else lqm_bias)
            b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tv, c_S_raw, M_S, G_obs_tr, M_Gs, m, nQ, delta)
            pred = det_c + t + eta * (B_kl_anc - 1.0) + pe
            if pred < best_pred:
                best_pred, best_cfg = pred, (t, eta, b, c_S_s, c_Q, M_S)
        t, eta, b, c_S, c_Q, M_S = best_cfg
        D = m * b
        S_ce, _, _, _ = _eval_kl_scores(
            h_ce, mh_ce, g1_ce, g2_ce, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta
        )
        assert np.all(S_ce <= M_S + 1e-9 * max(1.0, M_S))
        fac_S = 1.0 + b * (c_S - S_ce)
        fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
        assert np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)
        u_bet = c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
        out[sname] = (float(t), float(eta), float(u_bet))
    return out


def _eval_chi2_streams(streams, B_val, sc):
    hi = min(min(1.0, (B_val * B_val) / (4.0 * st["upper"][0]) + st["upper"][1]) for st in streams)
    lo = max(max(0.0, -(B_val * B_val) / (4.0 * st["lower"][0]) - st["lower"][1]) for st in streams)
    return lo * sc, hi * sc


def _eval_kl_streams(streams, B_val, sc):
    B_kl = float(np.log(1.0 + B_val ** 2))
    hi = min(min(1.0, st["upper"][0] + st["upper"][1] * (B_kl - 1.0) + st["upper"][2]) for st in streams)
    lo = max(max(0.0, -(st["lower"][0] + st["lower"][1] * (B_kl - 1.0) + st["lower"][2])) for st in streams)
    return lo * sc, hi * sc


def _job_block_a(job):
    obs_name, scen, tr = job
    X_all, Y1_all, Y2_all, sd_y = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"], _G["sd_y"]
    rng = np.random.default_rng(88000 + 137 * tr + (sum(ord(c) for c in (obs_name + "_" + scen)) % 991))
    p_nom = rng.permutation(len(X_all))
    idx32 = p_nom[:32000]
    idx16 = idx32[:16000]
    X32, Y32 = X_all[idx32], Y1_all[idx32]
    X16, Y16_1, Y16_2 = X_all[idx16], Y1_all[idx16], Y2_all[idx16]

    if scen == "R4":
        Y_r4 = _G["Y_r4"]
        Yq = Y_r4[rng.permutation(len(Y_r4))]
    elif scen == "R1":
        Y_r1 = _G["Y_r1"]
        Yq = Y_r1[rng.choice(len(Y_r1), size=12000, replace=False)]
    elif scen == "R3":
        Y_r3 = _G["Y_r3"]
        Yq = Y_r3[rng.choice(len(Y_r3), size=12000, replace=False)]
    else:
        raise ValueError(scen)

    h32, sc, _ = eval_obs(X32, obs_name)
    h16, _, _ = eval_obs(X16, obs_name)

    M_PAIR, N_CALLS, N_OBS = 16000, 32000, len(Yq)
    n_tr_p, n_tr_s1, n_tr_q = M_PAIR // 4, N_CALLS // 4, N_OBS // 4

    fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr_p], sd_y=sd_y)
    A0_1t, A1_1t, A2_1t = fam.design_mats(Y16_1[:n_tr_p], need_derivs=True)
    A0_2t, _, _ = fam.design_mats(Y16_2[:n_tr_p], need_derivs=False)
    A0_1c, _, _ = fam.design_mats(Y16_1[n_tr_p:], need_derivs=False)
    A0_2c, _, _ = fam.design_mats(Y16_2[n_tr_p:], need_derivs=False)
    A0_qt, A1_qt, _ = fam.design_mats(Yq[:n_tr_q], need_derivs=True)
    A0_qc, A1_qc, _ = fam.design_mats(Yq[n_tr_q:], need_derivs=True)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = fam.design_mats(Y32[:n_tr_s1], need_derivs=True)
    A0_s1c, _, _ = fam.design_mats(Y32[n_tr_s1:], need_derivs=False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)

    # ONE frozen bridge at anchor B0=0.376 for the simultaneous frontiers
    br2_anc = fam.fit_paired_bridge(
        h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
        B=0.376, eps1=0.0, eps2=0.0, transport_mode="auto",
        m_cert=M_PAIR - n_tr_p, nQ_cert=N_OBS - n_tr_q, alpha=0.05,
    )
    g1t, g2t = A0_1t @ br2_anc["w"], A0_2t @ br2_anc["w"]
    g1c, g2c = A0_1c @ br2_anc["w"], A0_2c @ br2_anc["w"]
    gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2_anc["w"])
    gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2_anc["w"])

    br1_anc = fam.fit_s1_bridge(
        h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1,
        B=0.376, eps1=0.0, eps2=0.0, transport_mode="auto",
        m_cert=N_CALLS - n_tr_s1, nQ_cert=N_OBS - n_tr_q, alpha=0.05,
    )
    gs1t, gs1c = A0_s1t @ br1_anc["w"], A0_s1c @ br1_anc["w"]
    gqt1, gsq_t1 = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1_anc["w"])
    gqc1, gsq_c1 = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1_anc["w"])

    # 1) Single-anchor simultaneous frontier (J=1, literally zero extra union bound!)
    st2_sim1 = [_fit_frozen_chi2_stream_k2(
        h16[:n_tr_p], g1t, g2t, gqt, gsq_t,
        h16[n_tr_p:], g1c, g2c, gqc, gsq_c,
        br2_anc["g_range"], br2_anc["L_g"], br2_anc["beta_g"], 0.376, 0.025
    )]
    st1_sim1 = [_fit_frozen_chi2_stream_k1(
        h32[:n_tr_s1], gs1t, gqt1, gsq_t1,
        h32[n_tr_s1:], gs1c, gqc1, gsq_c1,
        br1_anc["g_range"], br1_anc["L_g"], br1_anc["beta_g"], 0.376, 0.025
    )]

    # 2) 3-anchor simultaneous intersection frontier (J=3, delta = 0.05/6 per side)
    st2_sim3 = [
        _fit_frozen_chi2_stream_k2(
            h16[:n_tr_p], g1t, g2t, gqt, gsq_t,
            h16[n_tr_p:], g1c, g2c, gqc, gsq_c,
            br2_anc["g_range"], br2_anc["L_g"], br2_anc["beta_g"], ba, 0.05 / 6.0
        ) for ba in B_ANC_3
    ]
    st1_sim3 = [
        _fit_frozen_chi2_stream_k1(
            h32[:n_tr_s1], gs1t, gqt1, gsq_t1,
            h32[n_tr_s1:], gs1c, gqc1, gsq_c1,
            br1_anc["g_range"], br1_anc["L_g"], br1_anc["beta_g"], ba, 0.05 / 6.0
        ) for ba in B_ANC_3
    ]

    # Optional 3-anchor simultaneous LQM-KL frontier for h_2D
    kl_sim3 = None
    if obs_name == "W_2D_mSD_smooth":
        kl_sim3 = [
            _fit_frozen_kl_stream_k2(
                X16[:n_tr_p], h16[:n_tr_p], g1t, g2t, gqt, gsq_t,
                X16[n_tr_p:], h16[n_tr_p:], g1c, g2c, gqc, gsq_c,
                br2_anc["g_range"], br2_anc["L_g"], br2_anc["beta_g"], ba, 0.05 / 6.0
            ) for ba in B_ANC_3
        ]

    # Pointwise-tuned & FLCI across B_GRID (for R4; for R1/R3 also evaluate sim1/sim3 coverage!)
    rows_b = {}
    for B_val in B_GRID:
        lo2_s1, hi2_s1 = _eval_chi2_streams(st2_sim1, B_val, sc)
        lo1_s1, hi1_s1 = _eval_chi2_streams(st1_sim1, B_val, sc)
        lo2_s3, hi2_s3 = _eval_chi2_streams(st2_sim3, B_val, sc)
        lo1_s3, hi1_s3 = _eval_chi2_streams(st1_sim3, B_val, sc)

        entry = {
            "lo2_sim1": lo2_s1, "hi2_sim1": hi2_s1,
            "lo1_sim1": lo1_s1, "hi1_sim1": hi1_s1,
            "lo2_sim3": lo2_s3, "hi2_sim3": hi2_s3,
            "lo1_sim3": lo1_s3, "hi1_sim3": hi1_s3,
        }
        if kl_sim3 is not None:
            lok, hik = _eval_kl_streams(kl_sim3, B_val, sc)
            entry["lo2_kl_sim3"], entry["hi2_kl_sim3"] = lok, hik

        if scen == "R4":
            # Pointwise-tuned k=2, k=1, and split FLCI at each B_val
            br2 = fam.fit_paired_bridge(
                h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                m_cert=M_PAIR - n_tr_p, nQ_cert=N_OBS - n_tr_q, alpha=0.05,
            )
            g1t_b, g2t_b = A0_1t @ br2["w"], A0_2t @ br2["w"]
            g1c_b, g2c_b = A0_1c @ br2["w"], A0_2c @ br2["w"]
            gqt_b, gsq_tb = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
            gqc_b, gsq_cb = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
            c2 = certify_unified_k2(
                "chi2_zeroslack", X16[n_tr_p:], h16[n_tr_p:], g1c_b, g2c_b, gqc_b, gsq_cb,
                X16[:n_tr_p], h16[:n_tr_p], g1t_b, g2t_b, gqt_b, gsq_tb,
                br2["g_range"], br2["L_g"], br2["beta_g"], B_val, 0.0, 0.0,
                transport_mode=br2["mode"], alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]

            br1 = fam.fit_s1_bridge(
                h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1,
                B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                m_cert=N_CALLS - n_tr_s1, nQ_cert=N_OBS - n_tr_q, alpha=0.05,
            )
            gs1t_b, gs1c_b = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
            gqt1_b, gsq_t1b = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
            gqc1_b, gsq_c1b = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
            c1 = certify_archival_s1_coupled(
                "chi2_zeroslack", h32[n_tr_s1:], gs1c_b, gqc1_b, gsq_c1b,
                h32[:n_tr_s1], gs1t_b, gqt1_b, gsq_t1b,
                br1["g_range"], br1["L_g"], br1["beta_g"], B_val, 0.0, 0.0,
                transport_mode=br1["mode"], alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]

            r_c1 = h32[n_tr_s1:] - gs1c_b
            est_sp = float(np.mean(gqc1_b) + np.mean(r_c1))
            se_sp = float(np.sqrt(np.var(gqc1_b, ddof=1) / len(gqc1_b) + np.var(r_c1, ddof=1) / len(r_c1)))
            b_sp = float(B_val * np.std(r_c1, ddof=1))
            hw_sp = ak_cv(b_sp / max(se_sp, 1e-12), 0.05) * se_sp
            entry.update({
                "lo2_pw": c2["lo"] * sc, "hi2_pw": c2["hi"] * sc,
                "lo1_pw": c1["lo"] * sc, "hi1_pw": c1["hi"] * sc,
                "lo_fl": (est_sp - hw_sp) * sc, "hi_fl": (est_sp + hw_sp) * sc,
            })
        rows_b[str(B_val)] = entry

    return obs_name, scen, tr, rows_b


def run_block_a(n_workers: int = 8) -> dict:
    t0 = time.time()
    print("\n=== Block A (A2): Simultaneous B-Sensitivity Frontier [0.20, 1.00] (20 trials) ===", flush=True)
    d_nom = np.load(DATA_DIR / "nom_monash_k2.npz")
    d_r1 = np.load(DATA_DIR / "obs_closure_monash.npz")
    d_r3 = np.load(DATA_DIR / "obs_herwig7.npz")
    d_zw = np.load(DATA_DIR / "obs_zw_signal.npz")

    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    sd_y = np.std(Y1_nom, axis=0, ddof=1)
    Y_r1, X_r1 = d_r1["Y"].astype(float), d_r1["X"].astype(float)
    Y_r3, X_r3 = d_r3["Y"].astype(float), d_r3["X"].astype(float)
    Y_zw, X_zw = d_zw["Y"].astype(float), d_zw["X"].astype(float)

    rng_r4 = np.random.default_rng(777)
    idx_q = rng_r4.choice(len(Y_r1), size=10200, replace=False)
    idx_w = rng_r4.choice(len(Y_zw), size=1800, replace=False)
    Y_r4 = np.vstack([Y_r1[idx_q], Y_zw[idx_w]])

    obs_list = ["mean_mass", "mean_mSD", "W_2D_smooth", "W_2D_mSD_smooth"]
    truths = {}
    for obs in obs_list:
        hp, sc, _ = eval_obs(X_r1, obs)
        hh, _, _ = eval_obs(X_r3, obs)
        hw, _, _ = eval_obs(X_zw, obs)
        th_py8 = float(np.mean(hp)) * sc
        th_hw7 = float(np.mean(hh)) * sc
        th_r4 = (0.85 * th_py8 + 0.15 * float(np.mean(hw)) * sc)
        truths[obs] = {"R1": th_py8, "R3": th_hw7, "R4": th_r4}

    payload = {"X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y, "Y_r4": Y_r4, "Y_r1": Y_r1, "Y_r3": Y_r3}
    jobs = []
    for obs in obs_list:
        for scen in ("R4", "R1", "R3"):
            for tr in range(20):
                jobs.append((obs, scen, tr))

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker_a, initargs=(payload,)) as ex:
        raw = list(ex.map(_job_block_a, jobs))

    out = {"B_grid": B_GRID, "B_anchors_3": B_ANC_3, "truths": truths, "by_obs": {}}
    for obs in obs_list:
        th_py8 = truths[obs]["R1"]
        th_hw7 = truths[obs]["R3"]
        th_r4 = truths[obs]["R4"]
        r4_rows = [r for o, s, _, r in raw if o == obs and s == "R4"]
        r1_rows = [r for o, s, _, r in raw if o == obs and s == "R1"]
        r3_rows = [r for o, s, _, r in raw if o == obs and s == "R3"]

        def _excl(lo, hi, tv):
            return (lo > tv) or (hi < tv)

        obs_res = {"R4_by_B": {}, "null_simultaneous_cov_Bge0376": {}}
        # Check simultaneous null coverage across ALL B in B_GRID >= 0.376!
        for sc_nm, srows, th_t in (("R1", r1_rows, th_py8), ("R3", r3_rows, th_hw7)):
            for mkey, lk, hk in (("k2_sim1", "lo2_sim1", "hi2_sim1"), ("k2_sim3", "lo2_sim3", "hi2_sim3"), ("k1_sim3", "lo1_sim3", "hi1_sim3")):
                sim_cov = sum(
                    all(row[str(B)][lk] <= th_t <= row[str(B)][hk] for B in B_GRID if B >= 0.376)
                    for row in srows
                )
                obs_res["null_simultaneous_cov_Bge0376"][f"{sc_nm}_{mkey}"] = int(sim_cov)
            if obs == "W_2D_mSD_smooth":
                sim_kl = sum(
                    all(row[str(B)]["lo2_kl_sim3"] <= th_t <= row[str(B)]["hi2_kl_sim3"] for B in B_GRID if B >= 0.376)
                    for row in srows
                )
                obs_res["null_simultaneous_cov_Bge0376"][f"{sc_nm}_k2_kl_sim3"] = int(sim_kl)

        print(f"  [{obs}] Null sim cov (all B>=0.376): {obs_res['null_simultaneous_cov_Bge0376']}", flush=True)
        for B in B_GRID:
            bkey = str(B)
            w2_pw = np.array([r[bkey]["hi2_pw"] - r[bkey]["lo2_pw"] for r in r4_rows])
            w1_pw = np.array([r[bkey]["hi1_pw"] - r[bkey]["lo1_pw"] for r in r4_rows])
            wfl = np.array([r[bkey]["hi_fl"] - r[bkey]["lo_fl"] for r in r4_rows])
            w2_s1 = np.array([r[bkey]["hi2_sim1"] - r[bkey]["lo2_sim1"] for r in r4_rows])
            w1_s1 = np.array([r[bkey]["hi1_sim1"] - r[bkey]["lo1_sim1"] for r in r4_rows])
            w2_s3 = np.array([r[bkey]["hi2_sim3"] - r[bkey]["lo2_sim3"] for r in r4_rows])
            w1_s3 = np.array([r[bkey]["hi1_sim3"] - r[bkey]["lo1_sim3"] for r in r4_rows])

            b_dict = {
                "w_k1_pw": float(np.mean(w1_pw)),
                "w_fl_sp": float(np.mean(wfl)),
                "w_k2_pw": float(np.mean(w2_pw)),
                "w_k2_sim1": float(np.mean(w2_s1)),
                "w_k1_sim1": float(np.mean(w1_s1)),
                "w_k2_sim3": float(np.mean(w2_s3)),
                "w_k1_sim3": float(np.mean(w1_s3)),
                "gain_pw_vs_k1_pct": float((1.0 - np.mean(w2_pw) / np.mean(w1_pw)) * 100.0),
                "gain_pw_vs_fl_pct": float((1.0 - np.mean(w2_pw) / np.mean(wfl)) * 100.0),
                "gain_sim3_vs_k1sim3_pct": float((1.0 - np.mean(w2_s3) / np.mean(w1_s3)) * 100.0),
                "gain_sim3_vs_fl_pct": float((1.0 - np.mean(w2_s3) / np.mean(wfl)) * 100.0),
                "overhead_sim3_vs_pw_pct": float((np.mean(w2_s3) / np.mean(w2_pw) - 1.0) * 100.0),
                "wins_sim3_vs_k1sim3": int(np.sum(w2_s3 < w1_s3)),
                "wins_sim3_vs_fl": int(np.sum(w2_s3 < wfl)),
                "excl_py8_k1_pw": int(sum(_excl(r[bkey]["lo1_pw"], r[bkey]["hi1_pw"], th_py8) for r in r4_rows)),
                "excl_py8_fl": int(sum(_excl(r[bkey]["lo_fl"], r[bkey]["hi_fl"], th_py8) for r in r4_rows)),
                "excl_py8_k2_pw": int(sum(_excl(r[bkey]["lo2_pw"], r[bkey]["hi2_pw"], th_py8) for r in r4_rows)),
                "excl_py8_k2_sim1": int(sum(_excl(r[bkey]["lo2_sim1"], r[bkey]["hi2_sim1"], th_py8) for r in r4_rows)),
                "excl_py8_k2_sim3": int(sum(_excl(r[bkey]["lo2_sim3"], r[bkey]["hi2_sim3"], th_py8) for r in r4_rows)),
                "excl_both_k1_pw": int(sum(_excl(r[bkey]["lo1_pw"], r[bkey]["hi1_pw"], th_py8) and _excl(r[bkey]["lo1_pw"], r[bkey]["hi1_pw"], th_hw7) for r in r4_rows)),
                "excl_both_fl": int(sum(_excl(r[bkey]["lo_fl"], r[bkey]["hi_fl"], th_py8) and _excl(r[bkey]["lo_fl"], r[bkey]["hi_fl"], th_hw7) for r in r4_rows)),
                "excl_both_k2_pw": int(sum(_excl(r[bkey]["lo2_pw"], r[bkey]["hi2_pw"], th_py8) and _excl(r[bkey]["lo2_pw"], r[bkey]["hi2_pw"], th_hw7) for r in r4_rows)),
                "excl_both_k2_sim3": int(sum(_excl(r[bkey]["lo2_sim3"], r[bkey]["hi2_sim3"], th_py8) and _excl(r[bkey]["lo2_sim3"], r[bkey]["hi2_sim3"], th_hw7) for r in r4_rows)),
                "cov_R1_k2_sim3": int(sum(r[bkey]["lo2_sim3"] <= th_py8 <= r[bkey]["hi2_sim3"] for r in r1_rows)),
                "cov_R3_k2_sim3": int(sum(r[bkey]["lo2_sim3"] <= th_hw7 <= r[bkey]["hi2_sim3"] for r in r3_rows)),
                "cov_R4_k2_sim3": int(sum(r[bkey]["lo2_sim3"] <= th_r4 <= r[bkey]["hi2_sim3"] for r in r4_rows)),
            }
            if obs == "W_2D_mSD_smooth":
                wk = np.array([r[bkey]["hi2_kl_sim3"] - r[bkey]["lo2_kl_sim3"] for r in r4_rows])
                b_dict["w_k2_kl_sim3"] = float(np.mean(wk))
                b_dict["excl_py8_k2_kl_sim3"] = int(sum(_excl(r[bkey]["lo2_kl_sim3"], r[bkey]["hi2_kl_sim3"], th_py8) for r in r4_rows))
                b_dict["excl_both_k2_kl_sim3"] = int(sum(_excl(r[bkey]["lo2_kl_sim3"], r[bkey]["hi2_kl_sim3"], th_py8) and _excl(r[bkey]["lo2_kl_sim3"], r[bkey]["hi2_kl_sim3"], th_hw7) for r in r4_rows))
                b_dict["cov_R3_k2_kl_sim3"] = int(sum(r[bkey]["lo2_kl_sim3"] <= th_hw7 <= r[bkey]["hi2_kl_sim3"] for r in r3_rows))
            obs_res["R4_by_B"][bkey] = b_dict
            print(f"    B={B:5.3f}: k1={b_dict['w_k1_pw']:.4f} FL={b_dict['w_fl_sp']:.4f} k2_pw={b_dict['w_k2_pw']:.4f} "
                  f"k2_sim3={b_dict['w_k2_sim3']:.4f} (sim3 vs k1s3 -{b_dict['gain_sim3_vs_k1sim3_pct']:.1f}%, vs FL -{b_dict['gain_sim3_vs_fl_pct']:.1f}%) | "
                  f"Py8 excl k1/FL/k2pw/k2s3={b_dict['excl_py8_k1_pw']}/{b_dict['excl_py8_fl']}/{b_dict['excl_py8_k2_pw']}/{b_dict['excl_py8_k2_sim3']} "
                  f"(Both {b_dict['excl_both_k1_pw']}/{b_dict['excl_both_fl']}/{b_dict['excl_both_k2_pw']}/{b_dict['excl_both_k2_sim3']})", flush=True)
        out["by_obs"][obs] = obs_res

    out["wall_s"] = time.time() - t0
    print(f"=== Block A done in {out['wall_s']:.1f}s ===", flush=True)
    return out


# ===========================================================================
# Block B (A4): Phase-II PUPPI CRN D_max in {1.00, 2.00, 4.00} Sensitivity
#               (also repairs & updates primary D_max=1.00 R5_JES_betting!)
# ===========================================================================
def run_block_b(n_workers: int = 8) -> dict:
    import run_hllhc_analysis as rha

    t0 = time.time()
    print("\n=== Block B (A4): Exact Predictable-Betting Phase-II CRN D_max in {1.0, 2.0, 4.0} ===", flush=True)
    hllhc_json = BASE / "results_real_cpp_k2" / "real_cpp_hllhc_phase2_puppi_benchmark.json"
    hllhc_res = json.loads(hllhc_json.read_text()) if hllhc_json.exists() else None

    out = {"by_mu": {}}
    for mu in [0, 60, 140, 200]:
        dn = np.load(PDIR / f"phase2_puppi_mu{mu}_nom.npz")
        ok_p = dn["pass1_pair"] & dn["pass2_pair"] & dn["passj_pair"]
        ok_e = dn["pass1_extra"]
        Y32_all = np.vstack([dn["Y1_pair"][ok_p].astype(np.float64), dn["Y1_extra"][ok_e].astype(np.float64)])
        sd_y = np.std(Y32_all, axis=0) + 1e-12
        Y1p = dn["Y1_pair"][ok_p].astype(np.float64)
        Y1j = dn["Y1_jes_pair"][ok_p].astype(np.float64)

        crn_map = {}
        for dm in (1.00, 2.00, 4.00):
            crn_map[f"Dmax_{dm:.2f}"] = rha.crn_transfer_betting(Y1p, Y1j, sd_y, B=0.376, D_max=dm, delta_crn=0.005)
        print(f"  mu={mu:3d} CRN eps2_bet (EXACT): Dmax=1.0->{crn_map['Dmax_1.00']['eps2_P_betting']:.4f}, "
              f"2.0->{crn_map['Dmax_2.00']['eps2_P_betting']:.4f}, 4.0->{crn_map['Dmax_4.00']['eps2_P_betting']:.4f} "
              f"(plugin={crn_map['Dmax_1.00']['eps2_P_plugin']:.4f}, maxD={crn_map['Dmax_1.00']['D_max_emp']:.4f})", flush=True)

        jobs = []
        for dm in (1.00, 2.00, 4.00):
            eps_b = crn_map[f"Dmax_{dm:.2f}"]["eps2_P_betting"]
            for obs in ("mean_mass", "mean_mSD"):
                for tr in range(20):
                    jobs.append((f"Dmax_{dm:.2f}", obs, "R5_JES", tr, 0.376, eps_b, 0.045))

        with ProcessPoolExecutor(max_workers=n_workers, initializer=rha._init_worker, initargs=(mu,)) as ex:
            rows = list(ex.map(rha._run_trial, jobs))

        mu_out = {"crn": crn_map, "R5_JES_betting_by_Dmax": {}}
        for dm in (1.00, 2.00, 4.00):
            key = f"Dmax_{dm:.2f}"
            mu_out["R5_JES_betting_by_Dmax"][key] = {}
            for obs in ("mean_mass", "mean_mSD"):
                sub = [r for r in rows if r["suite"] == key and r["obs"] == obs]
                agg = rha.aggregate(sub)
                mu_out["R5_JES_betting_by_Dmax"][key][obs] = agg
                print(f"    mu={mu:3d} {key} {obs:9s}: eps2={agg['eps2']:.4f} | k1={agg['w_k1_mean']:.2f} "
                      f"FL={agg['w_fl_split_mean']:.2f} k2={agg['w_k2_mean']:.2f} "
                      f"(vs k1 -{agg['gain_k2_vs_k1_pct']:.1f}%, vs FL -{agg['gain_k2_vs_fl_split_pct']:.1f}%) "
                      f"cov={agg['cov_k2']}/20", flush=True)
        out["by_mu"][str(mu)] = mu_out

        # Patch primary Phase-II JSON with exact predictable-betting R5_JES_betting (D_max=1.00)!
        if hllhc_res is not None:
            hllhc_res["crn_jes25_by_mu"][str(mu)]["Dmax_1.00"] = crn_map["Dmax_1.00"]
            hllhc_res["crn_jes25_by_mu"][str(mu)]["Dmax_2.00"] = crn_map["Dmax_2.00"]
            hllhc_res["crn_jes25_by_mu"][str(mu)]["Dmax_4.00"] = crn_map["Dmax_4.00"]
            for obs in ("mean_mass", "mean_mSD"):
                hllhc_res["by_mu"][str(mu)]["R5_JES_betting"][obs] = mu_out["R5_JES_betting_by_Dmax"]["Dmax_1.00"][obs]

    if hllhc_res is not None:
        hllhc_json.write_text(json.dumps(hllhc_res, indent=2))
        print(f"  Updated primary Phase-II JSON with exact predictable-betting CRN: {hllhc_json}", flush=True)

    out["wall_s"] = time.time() - t0
    print(f"=== Block B done in {out['wall_s']:.1f}s ===", flush=True)
    return out


# ===========================================================================
# Block C (A3): Tuned/Regularized 6D OmniFold Controls (R4 & Witness B)
# ===========================================================================
def _fit_mlp_es_clf(Z_np, y_np, sw_np, hidden=64, epochs=30, lr=2e-3, wd=5e-4, bs=2048,
                    use_es=True, cosine_lr=False, seed=0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N, d = Z_np.shape

    if use_es:
        perm0 = rng.permutation(N)
        nv = max(1000, int(0.20 * N))
        iv, it = perm0[:nv], perm0[nv:]
        Z_tr = torch.from_numpy(Z_np[it])
        y_tr = torch.from_numpy(y_np[it])
        sw_tr = torch.from_numpy(sw_np[it])
        Z_va = torch.from_numpy(Z_np[iv])
        y_va = torch.from_numpy(y_np[iv])
        sw_va = torch.from_numpy(sw_np[iv])
    else:
        Z_tr = torch.from_numpy(Z_np)
        y_tr = torch.from_numpy(y_np)
        sw_tr = torch.from_numpy(sw_np)
        Z_va = y_va = sw_va = None

    net = nn.Sequential(
        nn.Linear(d, hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.SiLU(),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine_lr else None

    best_loss, best_state, wait = np.inf, None, 0
    n_tr = len(Z_tr)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            lg = net(Z_tr[idx]).squeeze(-1)
            loss = (F.binary_cross_entropy_with_logits(lg, y_tr[idx], reduction="none") * sw_tr[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
        if use_es:
            net.eval()
            with torch.no_grad():
                lg_v = net(Z_va).squeeze(-1)
                vloss = float((F.binary_cross_entropy_with_logits(lg_v, y_va, reduction="none") * sw_va).mean().item())
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 4:
                    break

    if use_es and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    @torch.no_grad()
    def predict_proba(Z_ev_np):
        t_ev = torch.from_numpy(Z_ev_np)
        out = []
        for i in range(0, len(t_ev), 8192):
            out.append(torch.sigmoid(net(t_ev[i : i + 8192]).squeeze(-1)).numpy())
        return np.concatenate(out).astype(np.float64)

    return predict_proba


def _run_single_omnifold_variant(Y_data, X_sim, Y_sim, variant: str, wd_override=None, ws_override=None, seed: int = 0):
    n_d, m_s = len(Y_data), len(Y_sim)
    mu_y, sd_y = Y_sim.mean(0), np.maximum(Y_sim.std(0), 1e-6)
    mu_x, sd_x = X_sim.mean(0), np.maximum(X_sim.std(0), 1e-6)
    Ys = ((Y_sim - mu_y) / sd_y).astype(np.float32)
    Yd = ((Y_data - mu_y) / sd_y).astype(np.float32)
    Xs = ((X_sim - mu_x) / sd_x).astype(np.float32)

    Zy = np.vstack([Yd, Ys])
    yy = np.concatenate([np.ones(n_d, np.float32), np.zeros(m_s, np.float32)])
    Zx = np.vstack([Xs, Xs])
    yx = np.concatenate([np.ones(m_s, np.float32), np.zeros(m_s, np.float32)])

    Wd = np.ones(n_d, dtype=np.float64) if wd_override is None else wd_override.astype(np.float64).copy()
    Ws = np.ones(m_s, dtype=np.float64) if ws_override is None else ws_override.astype(np.float64).copy()
    Wd *= m_s / max(Wd.sum(), 1e-8)
    Ws *= m_s / max(Ws.sum(), 1e-8)

    cfg = {
        "OF_baseline_64_it6":       dict(kind="mlp", hidden=64,  epochs=14, lr=5e-3, wd=1e-4, bs=4096, use_es=False, cosine=False, n_iter=6),
        "OF_mlp64_ES_it3":          dict(kind="mlp", hidden=64,  epochs=24, lr=3e-3, wd=5e-4, bs=4096, use_es=True,  cosine=True,  n_iter=3),
        "OF_mlp128_ES_it4":         dict(kind="mlp", hidden=128, epochs=24, lr=3e-3, wd=5e-4, bs=4096, use_es=True,  cosine=True,  n_iter=4),
        "OF_mlp128_ES_it6":         dict(kind="mlp", hidden=128, epochs=24, lr=3e-3, wd=5e-4, bs=4096, use_es=True,  cosine=True,  n_iter=6),
        "OF_gbdt_it4":              dict(kind="gbdt", n_iter=4),
        "OF_gbdt_it6":              dict(kind="gbdt", n_iter=6),
    }[variant]

    nu = np.ones(m_s, dtype=np.float64)
    for it in range(cfg["n_iter"]):
        mc_w = Ws * nu
        mc_w *= m_s / max(mc_w.sum(), 1e-8)
        sw_y = np.concatenate([Wd, mc_w]).astype(np.float32)

        if cfg["kind"] == "mlp":
            clf1 = _fit_mlp_es_clf(
                Zy, yy, sw_y, hidden=cfg["hidden"], epochs=cfg["epochs"], lr=cfg["lr"],
                wd=cfg["wd"], bs=cfg["bs"], use_es=cfg["use_es"], cosine_lr=cfg["cosine"],
                seed=seed + 37 * it,
            )
            p1 = np.clip(clf1(Ys), 0.005, 0.995)
        else:
            gb1 = HistGradientBoostingClassifier(
                max_depth=5, max_iter=100, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=8,
                random_state=seed + 37 * it,
            )
            gb1.fit(Zy, yy.astype(int), sample_weight=sw_y)
            p1 = np.clip(gb1.predict_proba(Ys)[:, 1], 0.005, 0.995)
        omega = nu * (p1 / (1.0 - p1))

        om_w = Ws * omega
        om_w *= m_s / max(om_w.sum(), 1e-8)
        sw_x = np.concatenate([om_w, Ws]).astype(np.float32)

        if cfg["kind"] == "mlp":
            clf2 = _fit_mlp_es_clf(
                Zx, yx, sw_x, hidden=cfg["hidden"], epochs=cfg["epochs"], lr=cfg["lr"],
                wd=cfg["wd"], bs=cfg["bs"], use_es=cfg["use_es"], cosine_lr=cfg["cosine"],
                seed=seed + 37 * it + 11,
            )
            p2 = np.clip(clf2(Xs), 0.005, 0.995)
        else:
            gb2 = HistGradientBoostingClassifier(
                max_depth=5, max_iter=100, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=8,
                random_state=seed + 37 * it + 11,
            )
            gb2.fit(Zx, yx.astype(int), sample_weight=sw_x)
            p2 = np.clip(gb2.predict_proba(Xs)[:, 1], 0.005, 0.995)
        nu = p2 / (1.0 - p2)
        nu *= m_s / max((Ws * nu).sum(), 1e-8)

    wf = Ws * nu
    wf /= max(wf.sum(), 1e-12)
    return wf


def _job_block_c_r4(job):
    variant, tr, boot_id = job
    X_nom, Y1_nom = _G["X_nom"], _G["Y1_nom"]
    Y_r4 = _G["Y_r4"]
    rng = np.random.default_rng(51000 + 97 * tr)
    idx32 = rng.permutation(len(X_nom))[:32000]
    X32, Y32 = X_nom[idx32], Y1_nom[idx32]
    H32 = eval_H(X32)

    wd_ov = ws_ov = None
    if boot_id >= 0:
        rng_b = np.random.default_rng(910000 + 1009 * tr + 71 * boot_id)
        wd_ov = rng_b.poisson(1.0, size=len(Y_r4)).astype(np.float64)
        ws_ov = rng_b.poisson(1.0, size=len(Y32)).astype(np.float64)

    seed = 77000 + 311 * tr + 19 * (boot_id + 1) + (sum(ord(c) for c in variant) % 97)
    wf = _run_single_omnifold_variant(Y_r4, X32, Y32, variant, wd_ov, ws_ov, seed=seed)
    est = wf @ H32
    return variant, tr, boot_id, est.tolist()


def _job_block_c_witness(job):
    variant, side = job
    X_nom, Y1_nom = _G["X_nom"], _G["Y1_nom"]
    Yq = _G["Y_wit_plus"] if side == "plus" else _G["Y_wit_minus"]
    rng = np.random.default_rng(62000)
    idx32 = rng.permutation(len(X_nom))[:32000]
    X32, Y32 = X_nom[idx32], Y1_nom[idx32]
    wf = _run_single_omnifold_variant(Yq, X32, Y32, variant, seed=63000 + (0 if side == "plus" else 100))
    m_est = float(wf @ np.clip(X32[:, 0], 0.0, 160.0))
    return variant, side, m_est


def run_block_c(n_workers: int = 8) -> dict:
    t0 = time.time()
    print("\n=== Block C (A3): Tuned/Regularized 6D OmniFold Controls (R4 + Witness B) ===", flush=True)
    d_nom = np.load(DATA_DIR / "nom_monash_k2.npz")
    d_r1 = np.load(DATA_DIR / "obs_closure_monash.npz")
    d_zw = np.load(DATA_DIR / "obs_zw_signal.npz")

    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    Y_r1, X_r1 = d_r1["Y"].astype(float), d_r1["X"].astype(float)
    Y_zw, X_zw = d_zw["Y"].astype(float), d_zw["X"].astype(float)

    # Exact fixed-target R4 mixture matching Table S1
    rng_r4 = np.random.default_rng(777)
    idx_q = rng_r4.choice(len(Y_r1), size=10200, replace=False)
    idx_w = rng_r4.choice(len(Y_zw), size=1800, replace=False)
    Y_r4 = np.vstack([Y_r1[idx_q], Y_zw[idx_w]])
    X_r4 = np.vstack([X_r1[idx_q], X_zw[idx_w]])
    truth_r4 = eval_H(X_r4).mean(axis=0)

    # Reconstruct exact Split-B Witness B (B=0.465, 4.61 GeV, independent seed Y2) matching run_inpac_p0_p1_p2_ult_audit.py!
    from run_inpac_q4_info_limit_audit import UniversalKernel6D, fit_psd_paired_ridge
    rng_sp = np.random.default_rng(20261217)
    perm_sp = rng_sp.permutation(len(X_nom))
    n_tr, n_f = 24000, 16000
    idx_f, idx_v, idx_te = perm_sp[:n_f], perm_sp[n_f:n_tr], perm_sp[n_tr:]
    X_f, Y1_f, Y2_f = X_nom[idx_f], Y1_nom[idx_f], Y2_nom[idx_f]
    X_v, Y1_v, Y2_v = X_nom[idx_v], Y1_nom[idx_v], Y2_nom[idx_v]
    X_tr, Y1_tr, Y2_tr = X_nom[perm_sp[:n_tr]], Y1_nom[perm_sp[:n_tr]], Y2_nom[perm_sp[:n_tr]]
    X_te, Y1_te, Y2_te = X_nom[idx_te], Y1_nom[idx_te], Y2_nom[idx_te]

    M_CAP = 160.0
    h_f = np.clip(X_f[:, 0], 0.0, M_CAP) / M_CAP
    h_v = np.clip(X_v[:, 0], 0.0, M_CAP) / M_CAP
    h_tr = np.clip(X_tr[:, 0], 0.0, M_CAP) / M_CAP
    h_te = np.clip(X_te[:, 0], 0.0, M_CAP) / M_CAP

    uk6 = UniversalKernel6D.fit(Y1_f, n_centers=220, seed=2026)
    lams = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    w6k, _, _ = fit_psd_paired_ridge(uk6.design(Y1_f), uk6.design(Y2_f), h_f, uk6.design(Y1_v), uk6.design(Y2_v), h_v, lams)
    g1_tr, g2_tr = uk6.design(Y1_tr) @ w6k, uk6.design(Y2_tr) @ w6k
    g1_te, g2_te = uk6.design(Y1_te) @ w6k, uk6.design(Y2_te) @ w6k

    Y1_lin_tr = np.hstack([np.ones((n_tr, 1)), Y1_tr])
    Y2_lin_tr = np.hstack([np.ones((n_tr, 1)), Y2_tr])
    H_lin = 0.5 * (Y1_lin_tr.T @ Y2_lin_tr + Y2_lin_tr.T @ Y1_lin_tr) / n_tr + 1e-6 * np.eye(7)
    r1_raw, r2_raw = h_tr - g1_tr, h_tr - g2_tr
    beta_lin = np.linalg.solve(H_lin, 0.5 * (Y2_lin_tr.T @ r1_raw + Y1_lin_tr.T @ r2_raw) / n_tr)
    r1_tr = r1_raw - (Y1_lin_tr @ beta_lin)
    mu_r = float(np.mean(r1_tr))
    sd_r = max(float(np.std(r1_tr, ddof=1)), 1e-12)

    Y1_lin_te = np.hstack([np.ones((len(h_te), 1)), Y1_te])
    Y2_lin_te = np.hstack([np.ones((len(h_te), 1)), Y2_te])
    z1B = np.clip((h_te - g1_te - (Y1_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)
    z2B = np.clip((h_te - g2_te - (Y2_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)
    hB = h_te * M_CAP

    from scipy.optimize import brentq
    def _bhat_plus(c):
        sh = float(max(np.max(c * z1B), np.max(c * z2B)))
        e1, e2 = np.exp(c * z1B - sh), np.exp(c * z2B - sh)
        n_p = 0.5 * (float(np.mean(e1)) + float(np.mean(e2)))
        w1, w2 = e1 / n_p, e2 / n_p
        return float(np.sqrt(max(0.0, np.mean((w1 - 1.0) * (w2 - 1.0)))))
    c_star = brentq(lambda c: _bhat_plus(c) - 0.465, 0.1, 1.4)
    p_plus = np.exp(c_star * z1B - np.max(c_star * z1B)); p_plus /= p_plus.sum()
    p_minus = np.exp(-c_star * z1B - np.max(-c_star * z1B)); p_minus /= p_minus.sum()
    eh_plus = float(p_plus @ hB)
    eh_minus = float(p_minus @ hB)
    rng_w = np.random.default_rng(2026)
    Y_wit_plus = Y2_te[rng_w.choice(len(Y2_te), size=12000, replace=True, p=p_plus)]
    Y_wit_minus = Y2_te[rng_w.choice(len(Y2_te), size=12000, replace=True, p=p_minus)]
    print(f"  Reconstructed exact Split-B Witness B (B=0.465): E+[m]={eh_plus:.2f}, E-[m]={eh_minus:.2f}, delta={eh_plus-eh_minus:.2f} GeV", flush=True)

    payload = {
        "X_nom": X_nom, "Y1_nom": Y1_nom, "Y_r4": Y_r4,
        "Y_wit_plus": Y_wit_plus, "Y_wit_minus": Y_wit_minus,
    }
    variants = [
        "OF_baseline_64_it6",
        "OF_mlp64_ES_it3",
        "OF_mlp128_ES_it4",
        "OF_mlp128_ES_it6",
        "OF_gbdt_it4",
        "OF_gbdt_it6",
    ]
    jobs_r4 = [(v, tr, -1) for v in variants for tr in range(5)]
    # Add 15 cold-start bootstraps on Trial 0 for best tuned MLP & GBDT variants!
    for v_boot in ("OF_mlp128_ES_it4", "OF_gbdt_it4"):
        for b in range(15):
            jobs_r4.append((v_boot, 0, b))

    jobs_wit = [(v, side) for v in ("OF_baseline_64_it6", "OF_mlp128_ES_it4", "OF_gbdt_it4") for side in ("plus", "minus")]

    print(f"  Submitting {len(jobs_r4)} R4 + {len(jobs_wit)} Witness B jobs to {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker_a, initargs=(payload,)) as ex:
        res_r4 = []
        for idx_j, row in enumerate(ex.map(_job_block_c_r4, jobs_r4), 1):
            res_r4.append(row)
            if idx_j % 10 == 0 or idx_j == len(jobs_r4):
                print(f"    Block C R4 progress: {idx_j}/{len(jobs_r4)} ({time.time()-t0:.1f}s)", flush=True)
        res_wit = list(ex.map(_job_block_c_witness, jobs_wit))

    out = {"truth_r4": {"mean_mass": float(truth_r4[11]), "W_win": float(truth_r4[10])},
           "witness_truth": {"eh_plus": eh_plus, "eh_minus": eh_minus, "delta_true": eh_plus - eh_minus},
           "r4_variants": {}, "witness_variants": {}}

    for v in variants:
        pts = [np.array(est) for vv, tr, bid, est in res_r4 if vv == v and bid == -1]
        w1s = [w1_binned(e[:10], truth_r4[:10], BIN_EDGES) for e in pts]
        ms = [float(e[11]) for e in pts]
        wws = [float(e[10]) for e in pts]
        v_res = {
            "n_trials": len(pts),
            "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
            "mean_mass_bias": float(np.mean(ms) - truth_r4[11]),
            "mean_mass_rmse": float(np.sqrt(np.mean((np.array(ms) - truth_r4[11]) ** 2))),
            "W_win_bias": float(np.mean(wws) - truth_r4[10]),
            "W_win_rmse": float(np.sqrt(np.mean((np.array(wws) - truth_r4[10]) ** 2))),
        }
        boots = [np.array(est) for vv, tr, bid, est in res_r4 if vv == v and tr == 0 and bid >= 0]
        if len(boots) >= 10:
            B_arr = np.vstack(boots)
            pt0 = [np.array(est) for vv, tr, bid, est in res_r4 if vv == v and tr == 0 and bid == -1][0]
            se = np.std(B_arr[:, :10], axis=0, ddof=1)
            z_all = np.abs(B_arr[:, :10] - B_arr[:, :10].mean(0)) / np.maximum(se, 1e-8)
            t_sim = max(float(np.quantile(np.max(z_all, axis=1), 0.95)), float(sp_t.ppf(1.0 - 0.05 / 20.0, df=len(boots) - 1)))
            lo_sim, hi_sim = pt0[:10] - t_sim * se, pt0[:10] + t_sim * se
            cov_sim = int(np.all((lo_sim <= truth_r4[:10]) & (truth_r4[:10] <= hi_sim)))
            n_bins_cov = int(np.sum((lo_sim <= truth_r4[:10]) & (truth_r4[:10] <= hi_sim)))
            # 9-dof Mahalanobis chi2 on bins 0..8
            cov_mat = np.cov(B_arr[:, :9], rowvar=False) + 1e-10 * np.eye(9)
            diff9 = pt0[:9] - truth_r4[:9]
            chi2_9 = float(diff9 @ np.linalg.solve(cov_mat, diff9))
            v_res["boot20_trial0"] = {
                "sim10_covered": cov_sim, "bins_covered_of_10": n_bins_cov, "chi2_9dof": chi2_9,
                "mean_mass_se": float(np.std(B_arr[:, 11], ddof=1)),
            }
        out["r4_variants"][v] = v_res
        b_str = f" | boot20 sim10={v_res['boot20_trial0']['sim10_covered']} ({v_res['boot20_trial0']['bins_covered_of_10']}/10, chi2_9={v_res['boot20_trial0']['chi2_9dof']:.1f})" if "boot20_trial0" in v_res else ""
        print(f"  [{v:20s}] W1={v_res['W1_mean']:.3f}+/-{v_res['W1_sd']:.3f} | m_bias={v_res['mean_mass_bias']:+.3f} "
              f"m_rmse={v_res['mean_mass_rmse']:.3f} | Wwin_rmse={v_res['W_win_rmse']:.4f}{b_str}", flush=True)

    for v in ("OF_baseline_64_it6", "OF_mlp128_ES_it4", "OF_gbdt_it4"):
        mp = [m for vv, sd, m in res_wit if vv == v and sd == "plus"][0]
        mm = [m for vv, sd, m in res_wit if vv == v and sd == "minus"][0]
        out["witness_variants"][v] = {"m_plus": mp, "m_minus": mm, "recovered_delta": mp - mm}
        print(f"  [Witness B {v:20s}] Q+={mp:.2f}, Q-={mm:.2f}, recovered={mp-mm:+.2f} GeV (vs true {eh_plus-eh_minus:.2f} GeV)", flush=True)

    out["wall_s"] = time.time() - t0
    print(f"=== Block C done in {out['wall_s']:.1f}s ===", flush=True)
    return out


def main():
    t_all = time.time()
    n_workers = int(os.environ.get("V7_WORKERS", "8"))
    res = {
        "block_a_B_frontier": run_block_a(n_workers=n_workers),
        "block_b_phase2_Dmax": run_block_b(n_workers=n_workers),
        "block_c_tuned_omnifold": run_block_c(n_workers=n_workers),
        "total_wall_s": 0.0,
    }
    res["total_wall_s"] = time.time() - t_all
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n=== ALL V7 PRL POLISH BENCHMARKS SAVED TO {OUT_JSON} in {res['total_wall_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
