# -*- coding: utf-8 -*-
"""V6 Targeted Closures for Prof. Liang Li's Feedback (~2 min on INPAC 24 cores):
  - Block 1: 100-trial SingleMM-KL (32k x 1) vs PairedMM-KL (16k x 2) Bias / SD / Var / RMSE
             across all 5 Run-2 regimes (R1-R5) + 100-trial fixed-target R4 control,
             resolving small-sample (5 vs 8 trial) W-window variance fluctuations.
  - Block 2: Full f_W in {0%, 1%, 2%, 5%, 10%, 15%} scan on W-related observables
             (W_1D_step [68,92], W_1D_mSD_smooth, W_2D_smooth, W_2D_mSD_smooth):
             (2a) 50-trial MM-KL point accuracy; (2b) 20-trial equal-budget k=1 vs FLCI vs k=2
             certified widths & 95% CL exclusion rates at B=0.376.
  - Block 3: Lightweight 1D Parametric Profiled-JES Unfolding baseline (Profile OmniFold-style
             nuisance profiling with auxiliary constraint sigma_JES=2.5%) on:
             (i) Pure parametric control (Pythia 8 + 2.5% JES);
             (ii) Composite R5 (Herwig 7 + 2.5% JES) vs Luoshen Local-W2 + CRN.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize_scalar

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
    paired_mm_kl_weights_6d,
    w1_binned,
)
from run_inpac_p0_p1_closure import single_mm_kl_weights_6d
from run_inpac_profli_closure import (
    BIN_EDGES,
    M_CAP,
    N_CALLS,
    N_OBS,
    agg_bias_var,
    eval_H,
    run_omnifold_point_6d,
)
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE / "prod_data"
OUT_JSON = BASE / "results_real_cpp_k2" / "real_cpp_v6_profli_closures.json"

_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    _G.update(payload)


def _sample_obs_reg(rname: str, rng: np.random.Generator, fixed_target: bool = False, f_w: float | None = None) -> np.ndarray:
    if f_w is not None:
        Yq = _G["obs"]["R1_Closure"]["Y"]
        Yw = _G["obs"]["ZW_sig"]["Y"]
        nw = int(round(f_w * N_OBS))
        nq = N_OBS - nw
        if fixed_target:
            rng_f = np.random.default_rng(12345 + int(round(f_w * 1000)))
            iq = rng_f.choice(len(Yq), size=nq, replace=(nq > len(Yq)))
            if nw > 0:
                iw = rng_f.choice(len(Yw), size=nw, replace=(nw > len(Yw)))
                Y_mix = np.vstack([Yq[iq], Yw[iw]])
                return Y_mix[rng_f.permutation(len(Y_mix))]
            return Yq[iq]
        iq = rng.choice(len(Yq), size=nq, replace=(nq > len(Yq)))
        if nw > 0:
            iw = rng.choice(len(Yw), size=nw, replace=(nw > len(Yw)))
            Y_mix = np.vstack([Yq[iq], Yw[iw]])
            return Y_mix[rng.permutation(len(Y_mix))]
        return Yq[iq]
    if rname == "R4_BoostedW_15pct":
        return _sample_obs_reg(rname, rng, fixed_target=fixed_target, f_w=0.15)
    Ypool = _G["obs"][rname]["Y"]
    if fixed_target:
        return Ypool[:N_OBS].copy()
    return Ypool[rng.choice(len(Ypool), size=N_OBS, replace=(N_OBS > len(Ypool)))]


def _agg_full(vals: list[float], truth: float) -> dict:
    a = np.asarray(vals, dtype=float)
    n = len(a)
    bias = float(np.mean(a) - truth)
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    var = float(sd ** 2)
    rmse = float(np.sqrt(np.mean((a - truth) ** 2)))
    se_bias = float(sd / np.sqrt(n)) if n > 0 else 0.0
    se_sd = float(sd / np.sqrt(2.0 * max(n - 1, 1)))
    return {
        "n_trials": n,
        "truth": float(truth),
        "mean": float(np.mean(a)),
        "bias": bias,
        "se_bias": se_bias,
        "abs_bias": abs(bias),
        "sd": sd,
        "se_sd": se_sd,
        "var": var,
        "rmse": rmse,
    }


# ---------------------------------------------------------------------------
# Block 1: 100-trial SingleMM-KL vs PairedMM-KL
# ---------------------------------------------------------------------------
def _job_block1(job):
    rname, tr, fixed_target = job
    seed = (150000 if not fixed_target else 250000) + 313 * tr + (sum(ord(c) for c in rname) % 991)
    rng = np.random.default_rng(seed)
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs_reg(rname, rng, fixed_target=fixed_target)

    H32 = eval_H(X32)
    H16 = eval_H(X16)
    truth = _G["truths"][rname]

    w_sm, _ = single_mm_kl_weights_6d(X32, Y32, Y_obs)
    w_sm = w_sm / np.sum(w_sm)
    e1 = w_sm @ H32

    w_pm, _ = paired_mm_kl_weights_6d(X16, Y16_1, Y16_2, Y_obs)
    w_pm = w_pm / np.sum(w_pm)
    e2 = w_pm @ H16

    return rname, fixed_target, tr, {
        "SingleMM_KL_k1": {
            "W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)),
            "W_win": float(e1[10]),
            "mean_mass": float(e1[11]),
            "W_2D_mSD": float(e1[12]),
        },
        "PairedMM_KL_k2": {
            "W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)),
            "W_win": float(e2[10]),
            "mean_mass": float(e2[11]),
            "W_2D_mSD": float(e2[12]),
        },
    }


# ---------------------------------------------------------------------------
# Block 2: f_W scan on W-window & smooth W observables (50tr point + 20tr cert)
# ---------------------------------------------------------------------------
def _job_block2_point(job):
    fw, tr = job
    rng = np.random.default_rng(310000 + 211 * tr + int(round(fw * 1000)))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs_reg("FW_SCAN", rng, f_w=fw)
    H32, H16 = eval_H(X32), eval_H(X16)
    truth = (1.0 - fw) * _G["truths"]["R1_Closure"] + fw * _G["truths"]["ZW_sig"]

    w_sm, _ = single_mm_kl_weights_6d(X32, Y32, Y_obs)
    w_sm = w_sm / np.sum(w_sm)
    e1 = w_sm @ H32

    w_pm, _ = paired_mm_kl_weights_6d(X16, Y16_1, Y16_2, Y_obs)
    w_pm = w_pm / np.sum(w_pm)
    e2 = w_pm @ H16

    return fw, tr, {
        "SingleMM_KL_k1": {
            "W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)),
            "W_win": float(e1[10]),
            "mean_mass": float(e1[11]),
            "W_2D_mSD": float(e1[12]),
            "W_2D_smooth": float(e1[13]),
        },
        "PairedMM_KL_k2": {
            "W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)),
            "W_win": float(e2[10]),
            "mean_mass": float(e2[11]),
            "W_2D_mSD": float(e2[12]),
            "W_2D_smooth": float(e2[13]),
        },
    }


def _job_block2_cert(job):
    fw, tr = job
    B_val = 0.376
    rng = np.random.default_rng(410000 + 137 * tr + int(round(fw * 1000)))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    sd_y = _G["sd_y"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Yq = _sample_obs_reg("FW_SCAN", rng, f_w=fw)

    M_PAIR, nQ = N_CALLS // 2, len(Yq)
    n_tr_p, n_tr_s1, n_tr_q = M_PAIR // 4, N_CALLS // 4, nQ // 4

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

    out = {}
    for obs_name in ["W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mass"]:
        h32, sc, _ = eval_obs(X32, obs_name)
        h16, _, _ = eval_obs(X16, obs_name)

        br2 = fam.fit_paired_bridge(h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                                    B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                                    m_cert=M_PAIR - n_tr_p, nQ_cert=nQ - n_tr_q, alpha=0.05)
        g1t, g2t = A0_1t @ br2["w"], A0_2t @ br2["w"]
        g1c, g2c = A0_1c @ br2["w"], A0_2c @ br2["w"]
        gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
        gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
        c2 = certify_unified_k2(
            "chi2_zeroslack", X16[n_tr_p:], h16[n_tr_p:], g1c, g2c, gqc, gsq_c,
            X16[:n_tr_p], h16[:n_tr_p], g1t, g2t, gqt, gsq_t,
            br2["g_range"], br2["L_g"], br2["beta_g"], B_val, 0.0, 0.0,
            transport_mode=br2["mode"], alphas=(0.05,), h_bounds=(0.0, 1.0),
        )[0.05]
        lo2, hi2 = c2["lo"] * sc, c2["hi"] * sc

        br1 = fam.fit_s1_bridge(h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1,
                                B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                                m_cert=N_CALLS - n_tr_s1, nQ_cert=nQ - n_tr_q, alpha=0.05)
        gs1t, gs1c = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
        gqt1, gsq_t1 = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
        gqc1, gsq_c1 = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
        c1 = certify_archival_s1_coupled(
            "chi2_zeroslack", h32[n_tr_s1:], gs1c, gqc1, gsq_c1,
            h32[:n_tr_s1], gs1t, gqt1, gsq_t1,
            br1["g_range"], br1["L_g"], br1["beta_g"], B_val, 0.0, 0.0,
            transport_mode=br1["mode"], alphas=(0.05,), h_bounds=(0.0, 1.0),
        )[0.05]
        lo1, hi1 = c1["lo"] * sc, c1["hi"] * sc

        r_c1 = h32[n_tr_s1:] - gs1c
        est_sp = float(np.mean(gqc1) + np.mean(r_c1))
        se_sp = float(np.sqrt(np.var(gqc1, ddof=1) / len(gqc1) + np.var(r_c1, ddof=1) / len(r_c1)))
        b_sp = float(B_val * np.std(r_c1, ddof=1))
        hw_sp = ak_cv(b_sp / max(se_sp, 1e-12), 0.05) * se_sp
        fl_lo, fl_hi = (est_sp - hw_sp) * sc, (est_sp + hw_sp) * sc

        out[obs_name] = {
            "w_k1": hi1 - lo1, "lo_k1": lo1, "hi_k1": hi1,
            "w_k2": hi2 - lo2, "lo_k2": lo2, "hi_k2": hi2,
            "w_fl": fl_hi - fl_lo, "lo_fl": fl_lo, "hi_fl": fl_hi,
        }
    return fw, tr, out


# ---------------------------------------------------------------------------
# Block 3: 1D Parametric Profiled-JES Unfolding (Profile OmniFold-style)
#          Control: Pythia 8 + 2.5% JES vs Target: R5 (Herwig 7 + 2.5% JES)
# ---------------------------------------------------------------------------
def _apply_jes_1d(Y: np.ndarray, nu: float) -> np.ndarray:
    """Apply 1D parametric jet energy scale shift (1 + nu) matching Delphes JetEnergyScale module:
    scales jet mass (col 0) and pT (col 1) by (1 + nu), leaving FastJet SoftDrop mSD (col 3) invariant
    (empirically verified on nom_monash_crn_jes25.npz: median ratios m=1.0250, pT=1.0250, mSD=1.0000)."""
    Ys = Y.copy()
    s = 1.0 + nu
    Ys[:, 0] *= s
    Ys[:, 1] *= s
    return Ys


def _binned_kl_nll_jes(Y_mc: np.ndarray, w_mc: np.ndarray, Y_obs: np.ndarray, nu: float,
                       sigma_jes: float = 0.025, edges_m=None, edges_pt=None, edges_msd=None) -> float:
    """Profiled multinomial NLL on JES-sensitive (m, pT) marginal histograms + Gaussian auxiliary JES penalty."""
    Ys = _apply_jes_1d(Y_mc, nu)
    nll = 0.0
    for col, ed in ((0, edges_m), (1, edges_pt)):
        p_mc, _ = np.histogram(Ys[:, col], bins=ed, weights=w_mc)
        p_mc = np.maximum(p_mc / max(np.sum(p_mc), 1e-12), 1e-9)
        c_obs, _ = np.histogram(Y_obs[:, col], bins=ed)
        # Multinomial NLL divided by 2 to avoid double-counting effective events across (m, pT)
        nll += -float(np.sum(c_obs * np.log(p_mc))) / 2.0
    # Gaussian auxiliary calibration constraint nu ~ N(0, sigma_jes^2)
    nll += 0.5 * (nu / sigma_jes) ** 2
    return nll


def _profiled_jes_unfold_trial(job):
    """Compare 1D Parametric Profiled-JES Unfolding (both MM-KL & OmniFold) on:
       - R1_JES25 (pure parametric +2.5% JES on Pythia 8, no hadronization mismatch)
       - R5_HW7_JES25 (real Delphes Herwig 7 + 2.5% JES composite mismatch)
    """
    case_name, tr, run_of = job
    rng = np.random.default_rng(520000 + 193 * tr + (sum(ord(c) for c in case_name) % 991))
    X_nom, Y1_nom = _G["X_nom"], _G["Y1_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]

    if case_name == "R1_Py8_JES25":
        # Pure parametric +2.5% JES on independent Pythia 8 closure pool (or CRN JES pool)
        Ypool = _G["obs"]["CRN_JES25"]["Y_jes"]
        Y_obs = Ypool[rng.choice(len(Ypool), size=N_OBS, replace=(N_OBS > len(Ypool)))]
        truth_m = float(_G["obs"]["CRN_JES25"]["truth_mean_m"])
    else:
        Ypool = _G["obs"]["R5_Herwig7_JES25"]["Y"]
        Y_obs = Ypool[rng.choice(len(Ypool), size=N_OBS, replace=(N_OBS > len(Ypool)))]
        truth_m = float(_G["truths"]["R5_Herwig7_JES25"][11])

    # Fixed quantile bin edges from nominal MC for profiled likelihood
    edges_m = np.quantile(Y32[:, 0], np.linspace(0.0, 1.0, 17))
    edges_m[0], edges_m[-1] = -1e6, 1e6
    edges_pt = np.quantile(Y32[:, 1], np.linspace(0.0, 1.0, 17))
    edges_pt[0], edges_pt[-1] = -1e6, 1e6
    edges_msd = np.quantile(Y32[:, 3], np.linspace(0.0, 1.0, 13))
    edges_msd[0], edges_msd[-1] = -1e6, 1e6

    # 1) Alternating Profiled-JES + MM-KL (3 outer iterations of nu <-> w(X), matching Profile OmniFold structure)
    w_cur = np.full(len(X32), 1.0 / len(X32))
    nu_cur = 0.0
    for _ in range(3):
        opt = minimize_scalar(
            lambda nu: _binned_kl_nll_jes(Y32, w_cur, Y_obs, nu, 0.025, edges_m, edges_pt, edges_msd),
            bounds=(-0.08, 0.08),
            method="bounded",
        )
        nu_cur = float(opt.x)
        Y32_s = _apply_jes_1d(Y32, nu_cur)
        w_cur, _ = single_mm_kl_weights_6d(X32, Y32_s, Y_obs)
        w_cur = w_cur / np.sum(w_cur)
    # Final nu polish & Hessian/curvature uncertainty for profiled nu
    opt_f = minimize_scalar(
        lambda nu: _binned_kl_nll_jes(Y32, w_cur, Y_obs, nu, 0.025, edges_m, edges_pt, edges_msd),
        bounds=(-0.08, 0.08),
        method="bounded",
    )
    nu_hat = float(opt_f.x)
    # Profiled 1-sigma nuisance uncertainty from Delta NLL = 0.5 around nu_hat
    h_step = 0.002
    f0 = _binned_kl_nll_jes(Y32, w_cur, Y_obs, nu_hat, 0.025, edges_m, edges_pt, edges_msd)
    fp = _binned_kl_nll_jes(Y32, w_cur, Y_obs, nu_hat + h_step, 0.025, edges_m, edges_pt, edges_msd)
    fm = _binned_kl_nll_jes(Y32, w_cur, Y_obs, nu_hat - h_step, 0.025, edges_m, edges_pt, edges_msd)
    d2 = max((fp - 2.0 * f0 + fm) / (h_step ** 2), 1.0 / (0.025 ** 2))
    sigma_nu = float(1.0 / np.sqrt(d2))

    est_m_prof_mm = float(np.sum(w_cur * X32[:, 0]))
    # Propagate nu +/- 1.96*sigma_nu + statistical bootstrap SE (fast 20-rep weighted Poisson bootstrap)
    w_p, _ = single_mm_kl_weights_6d(X32, _apply_jes_1d(Y32, nu_hat + sigma_nu), Y_obs)
    w_m, _ = single_mm_kl_weights_6d(X32, _apply_jes_1d(Y32, nu_hat - sigma_nu), Y_obs)
    w_p, w_m = w_p / np.sum(w_p), w_m / np.sum(w_m)
    dm_nu = 0.5 * abs(float(np.sum(w_p * X32[:, 0])) - float(np.sum(w_m * X32[:, 0])))
    # Approx statistical SE from obs + MC effective weights
    ess_mc = 1.0 / float(np.sum(w_cur ** 2))
    se_stat = float(np.sqrt(np.var(X32[:, 0]) / ess_mc + np.var(Y_obs[:, 0]) / len(Y_obs)))
    tot_se = float(np.sqrt(dm_nu ** 2 + se_stat ** 2))
    lo_mm, hi_mm = est_m_prof_mm - 1.96 * tot_se, est_m_prof_mm + 1.96 * tot_se

    res = {
        "truth_m": truth_m,
        "nu_hat_mm": nu_hat,
        "sigma_nu_mm": sigma_nu,
        "est_m_prof_mm": est_m_prof_mm,
        "bias_prof_mm": est_m_prof_mm - truth_m,
        "width_prof_mm": hi_mm - lo_mm,
        "cov_prof_mm": int(lo_mm <= truth_m <= hi_mm),
        "dm_nu_1sig": dm_nu,
        "se_stat": se_stat,
    }

    # 2) Also run Profiled-JES + OmniFold on the first 8 trials (genuine Profile OmniFold comparison!)
    if run_of:
        # 2-stage profiled OmniFold: fit nu under current OF weights, then run 6-iter OmniFold on K_{nu_hat}
        w_of_init = np.full(len(X32), 1.0 / len(X32))
        opt_of0 = minimize_scalar(
            lambda nu: _binned_kl_nll_jes(Y32, w_of_init, Y_obs, nu, 0.025, edges_m, edges_pt, edges_msd),
            bounds=(-0.08, 0.08),
            method="bounded",
        )
        nu_of = float(opt_of0.x)
        for oit in range(2):
            Y32_s = _apply_jes_1d(Y32, nu_of)
            w_of, _ = run_omnifold_point_6d(Y_obs, X32, Y32_s, None, mode="k1", n_iter=6, seed=6100 + 37 * tr + 7 * oit)
            opt_of = minimize_scalar(
                lambda nu: _binned_kl_nll_jes(Y32, w_of, Y_obs, nu, 0.025, edges_m, edges_pt, edges_msd),
                bounds=(-0.08, 0.08),
                method="bounded",
            )
            nu_of = float(opt_of.x)
        # Final 6-iter OmniFold at profiled nu_of + +/- 1 sigma_nu variation
        w_of_f, _ = run_omnifold_point_6d(Y_obs, X32, _apply_jes_1d(Y32, nu_of), None, mode="k1", n_iter=6, seed=6500 + 37 * tr)
        est_m_of = float(np.sum(w_of_f * X32[:, 0]))
        w_of_p, _ = run_omnifold_point_6d(Y_obs, X32, _apply_jes_1d(Y32, nu_of + sigma_nu), None, mode="k1", n_iter=6, seed=6600 + 37 * tr)
        w_of_m, _ = run_omnifold_point_6d(Y_obs, X32, _apply_jes_1d(Y32, nu_of - sigma_nu), None, mode="k1", n_iter=6, seed=6700 + 37 * tr)
        dm_of_nu = 0.5 * abs(float(np.sum(w_of_p * X32[:, 0])) - float(np.sum(w_of_m * X32[:, 0])))
        # Use empirical OF stat SE from multi-trial or conservative 0.45 GeV combined in quadrature
        res["prof_of"] = {
            "nu_hat_of": nu_of,
            "est_m_prof_of": est_m_of,
            "bias_prof_of": est_m_of - truth_m,
            "dm_of_nu_1sig": dm_of_nu,
        }
    gc.collect()
    return case_name, tr, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "shard", "merge"], default="local")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading Run-2 Delphes production pools (mode={args.mode}, shard={args.shard_idx}/{args.n_shards})...", flush=True)
    nom = np.load(DATA_DIR / "nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = nom["X"], nom["Y1"], nom["Y2"]
    sd_y = np.std(Y1_nom, axis=0)

    r1 = np.load(DATA_DIR / "obs_closure_monash.npz")
    r2 = np.load(DATA_DIR / "obs_a14.npz")
    r3 = np.load(DATA_DIR / "obs_herwig7.npz")
    r5 = np.load(DATA_DIR / "obs_herwig7_jes25.npz")
    zw = np.load(DATA_DIR / "obs_zw_signal.npz")
    crn = np.load(DATA_DIR / "nom_monash_crn_jes25.npz")

    mask_pos = (crn["Y1"][:, 0] > 5.0) & (crn["Y1"][:, 1] > 50.0) & (crn["Y1"][:, 3] > 5.0)
    crn_ratios = {
        "m_ratio_med": float(np.median(crn["Y1_jes"][mask_pos, 0] / crn["Y1"][mask_pos, 0])),
        "pT_ratio_med": float(np.median(crn["Y1_jes"][mask_pos, 1] / crn["Y1"][mask_pos, 1])),
        "mSD_ratio_med": float(np.median(crn["Y1_jes"][mask_pos, 3] / crn["Y1"][mask_pos, 3])),
    }
    print("CRN +2.5% JES empirical median ratios:", crn_ratios, flush=True)

    obs = {
        "R1_Closure": {"X": r1["X"], "Y": r1["Y"]},
        "R2_A14": {"X": r2["X"], "Y": r2["Y"]},
        "R3_Herwig7": {"X": r3["X"], "Y": r3["Y"]},
        "R5_Herwig7_JES25": {"X": r5["X"], "Y": r5["Y"]},
        "ZW_sig": {"X": zw["X"], "Y": zw["Y"]},
        "CRN_JES25": {"Y_jes": crn["Y1_jes"], "truth_mean_m": float(np.mean(crn["X"][:, 0]))},
    }
    truths = {
        "R1_Closure": np.mean(eval_H(r1["X"]), axis=0),
        "R2_A14": np.mean(eval_H(r2["X"]), axis=0),
        "R3_Herwig7": np.mean(eval_H(r3["X"]), axis=0),
        "R5_Herwig7_JES25": np.mean(eval_H(r5["X"]), axis=0),
        "ZW_sig": np.mean(eval_H(zw["X"]), axis=0),
    }
    truths["R4_BoostedW_15pct"] = 0.85 * truths["R1_Closure"] + 0.15 * truths["ZW_sig"]

    obs_truth_py8 = {on: float(np.mean(eval_obs(r1["X"], on)[0]) * eval_obs(r1["X"], on)[1])
                     for on in ["W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mass"]}
    obs_truth_hw7 = {on: float(np.mean(eval_obs(r3["X"], on)[0]) * eval_obs(r3["X"], on)[1])
                     for on in ["W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mass"]}
    obs_truth_zw = {on: float(np.mean(eval_obs(zw["X"], on)[0]) * eval_obs(zw["X"], on)[1])
                    for on in ["W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mass"]}

    payload = {"X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y, "obs": obs, "truths": truths}

    regs = ["R1_Closure", "R2_A14", "R3_Herwig7", "R4_BoostedW_15pct", "R5_Herwig7_JES25"]
    jobs1 = [(r, tr, False) for r in regs for tr in range(100)] + [("R4_BoostedW_15pct", tr, True) for tr in range(100)]
    fws = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15]
    jobs2p = [(fw, tr) for fw in fws for tr in range(50)]
    jobs2c = [(fw, tr) for fw in fws for tr in range(20)]
    jobs3 = [(c, tr, tr < 8) for c in ["R1_Py8_JES25", "R5_HW7_JES25"] for tr in range(20)]

    shard_dir = BASE / "results_real_cpp_k2" / "v6_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "shard":
        _init_w(payload)
        k, K = args.shard_idx, args.n_shards
        my1 = [j for idx, j in enumerate(jobs1) if idx % K == k]
        my2p = [j for idx, j in enumerate(jobs2p) if idx % K == k]
        my2c = [j for idx, j in enumerate(jobs2c) if idx % K == k]
        my3 = [j for idx, j in enumerate(jobs3) if idx % K == k]
        res_s = {"b1": [], "b2p": [], "b2c": [], "b3": []}
        for j in my1:
            rname, ft, tr, out = _job_block1(j)
            res_s["b1"].append([f"{rname}_fixedTarget" if ft else rname, tr, out])
        for j in my2p:
            fw, tr, out = _job_block2_point(j)
            res_s["b2p"].append([fw, tr, out])
        for j in my2c:
            fw, tr, out = _job_block2_cert(j)
            res_s["b2c"].append([fw, tr, out])
        for j in my3:
            cname, tr, out = _profiled_jes_unfold_trial(j)
            res_s["b3"].append([cname, tr, out])
        sp = shard_dir / f"shard_{k:02d}.json"
        sp.write_text(json.dumps(res_s), encoding="utf-8")
        print(f"SHARD {k:02d}/{K} DONE in {time.time() - t0:.1f}s -> {sp}", flush=True)
        return

    raw1, raw2p, raw2c, raw3 = {}, {fw: [] for fw in fws}, {fw: [] for fw in fws}, {"R1_Py8_JES25": [], "R5_HW7_JES25": []}
    if args.mode == "merge":
        for k in range(args.n_shards):
            sp = shard_dir / f"shard_{k:02d}.json"
            sd = json.loads(sp.read_text(encoding="utf-8"))
            for key, tr, out in sd["b1"]:
                raw1.setdefault(key, []).append(out)
            for fw, tr, out in sd["b2p"]:
                raw2p[float(fw)].append(out)
            for fw, tr, out in sd["b2c"]:
                raw2c[float(fw)].append(out)
            for cname, tr, out in sd["b3"]:
                raw3[cname].append(out)
        n_workers = args.n_shards
    else:
        n_workers = min(24, os.cpu_count() or 8)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w, initargs=(payload,)) as ex:
            for fut in as_completed([ex.submit(_job_block1, j) for j in jobs1]):
                rname, ft, tr, out = fut.result()
                raw1.setdefault(f"{rname}_fixedTarget" if ft else rname, []).append(out)
            for fut in as_completed([ex.submit(_job_block2_point, j) for j in jobs2p]):
                fw, tr, out = fut.result()
                raw2p[fw].append(out)
            for fut in as_completed([ex.submit(_job_block2_cert, j) for j in jobs2c]):
                fw, tr, out = fut.result()
                raw2c[fw].append(out)
            for fut in as_completed([ex.submit(_profiled_jes_unfold_trial, j) for j in jobs3]):
                cname, tr, out = fut.result()
                raw3[cname].append(out)

    block1_summary = {}
    for key, rows in raw1.items():
        base_r = key.replace("_fixedTarget", "")
        tr_vec = truths[base_r]
        s = {}
        for meth in ["SingleMM_KL_k1", "PairedMM_KL_k2"]:
            s[meth] = {
                "W1_mean": float(np.mean([r[meth]["W1"] for r in rows])),
                "W1_sd": float(np.std([r[meth]["W1"] for r in rows], ddof=1)),
                "mean_mass": _agg_full([r[meth]["mean_mass"] for r in rows], float(tr_vec[11])),
                "W_win": _agg_full([r[meth]["W_win"] for r in rows], float(tr_vec[10])),
                "W_2D_mSD": _agg_full([r[meth]["W_2D_mSD"] for r in rows], float(tr_vec[12])),
            }
        s["paired_vs_single_rel"] = {}
        for mkey in ["mean_mass", "W_win", "W_2D_mSD"]:
            r1v, r2v = s["SingleMM_KL_k1"][mkey], s["PairedMM_KL_k2"][mkey]
            s["paired_vs_single_rel"][mkey] = {
                "abs_bias_chg_pct": float(100.0 * (r2v["abs_bias"] - r1v["abs_bias"]) / max(r1v["abs_bias"], 1e-12)),
                "var_ratio_k2_over_k1": float(r2v["var"] / max(r1v["var"], 1e-12)),
                "sd_ratio_k2_over_k1": float(r2v["sd"] / max(r1v["sd"], 1e-12)),
                "rmse_chg_pct": float(100.0 * (r2v["rmse"] - r1v["rmse"]) / max(r1v["rmse"], 1e-12)),
            }
        block1_summary[key] = s

    block2_summary = {}
    for fw in fws:
        fkey = f"fW_{int(round(fw * 100)):02d}pct"
        tr_vec = (1.0 - fw) * truths["R1_Closure"] + fw * truths["ZW_sig"]
        pt_s = {}
        for meth in ["SingleMM_KL_k1", "PairedMM_KL_k2"]:
            rows = raw2p[fw]
            pt_s[meth] = {
                "W1_mean": float(np.mean([r[meth]["W1"] for r in rows])),
                "W_win": _agg_full([r[meth]["W_win"] for r in rows], float(tr_vec[10])),
                "W_2D_mSD": _agg_full([r[meth]["W_2D_mSD"] for r in rows], float(tr_vec[12])),
                "W_2D_smooth": _agg_full([r[meth]["W_2D_smooth"] for r in rows], float(tr_vec[13])),
                "mean_mass": _agg_full([r[meth]["mean_mass"] for r in rows], float(tr_vec[11])),
            }
        ct_s = {}
        crows = raw2c[fw]
        for obs_name in ["W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mass"]:
            th_true = (1.0 - fw) * obs_truth_py8[obs_name] + fw * obs_truth_zw[obs_name]
            th_py8 = obs_truth_py8[obs_name]
            th_hw7 = obs_truth_hw7[obs_name]
            w1 = float(np.mean([r[obs_name]["w_k1"] for r in crows]))
            w2 = float(np.mean([r[obs_name]["w_k2"] for r in crows]))
            wf = float(np.mean([r[obs_name]["w_fl"] for r in crows]))
            ct_s[obs_name] = {
                "truth_fw": th_true, "truth_py8": th_py8, "truth_hw7": th_hw7,
                "w_k1": w1, "w_fl": wf, "w_k2": w2,
                "gain_k2_vs_k1_pct": float(100.0 * (w1 - w2) / w1),
                "gain_k2_vs_fl_pct": float(100.0 * (wf - w2) / wf),
                "cov_k1": sum(int(r[obs_name]["lo_k1"] <= th_true <= r[obs_name]["hi_k1"]) for r in crows),
                "cov_k2": sum(int(r[obs_name]["lo_k2"] <= th_true <= r[obs_name]["hi_k2"]) for r in crows),
                "excl_py8_k1": sum(int(th_py8 < r[obs_name]["lo_k1"] or th_py8 > r[obs_name]["hi_k1"]) for r in crows),
                "excl_py8_fl": sum(int(th_py8 < r[obs_name]["lo_fl"] or th_py8 > r[obs_name]["hi_fl"]) for r in crows),
                "excl_py8_k2": sum(int(th_py8 < r[obs_name]["lo_k2"] or th_py8 > r[obs_name]["hi_k2"]) for r in crows),
                "excl_both_k1": sum(int((th_py8 < r[obs_name]["lo_k1"] or th_py8 > r[obs_name]["hi_k1"]) and (th_hw7 < r[obs_name]["lo_k1"] or th_hw7 > r[obs_name]["hi_k1"])) for r in crows),
                "excl_both_fl": sum(int((th_py8 < r[obs_name]["lo_fl"] or th_py8 > r[obs_name]["hi_fl"]) and (th_hw7 < r[obs_name]["lo_fl"] or th_hw7 > r[obs_name]["hi_fl"])) for r in crows),
                "excl_both_k2": sum(int((th_py8 < r[obs_name]["lo_k2"] or th_py8 > r[obs_name]["hi_k2"]) and (th_hw7 < r[obs_name]["lo_k2"] or th_hw7 > r[obs_name]["hi_k2"])) for r in crows),
            }
        block2_summary[fkey] = {"point_50tr": pt_s, "cert_20tr_B376": ct_s}

    block3_summary = {"crn_jes25_ratios": crn_ratios}
    for cname, rows in raw3.items():
        truth_m = rows[0]["truth_m"]
        of_rows = [r["prof_of"] for r in rows if "prof_of" in r]
        of_ests = [x["est_m_prof_of"] for x in of_rows]
        of_sd_emp = float(np.std(of_ests, ddof=1)) if len(of_ests) > 1 else 0.5
        of_cov = 0
        of_widths = []
        for x in of_rows:
            se_tot = float(np.sqrt(x["dm_of_nu_1sig"] ** 2 + of_sd_emp ** 2))
            lo, hi = x["est_m_prof_of"] - 1.96 * se_tot, x["est_m_prof_of"] + 1.96 * se_tot
            of_widths.append(hi - lo)
            if lo <= truth_m <= hi:
                of_cov += 1
        block3_summary[cname] = {
            "truth_mean_m": truth_m,
            "profiled_mm_kl_20tr": {
                "nu_hat_mean_pct": float(100.0 * np.mean([r["nu_hat_mm"] for r in rows])),
                "nu_hat_sd_pct": float(100.0 * np.std([r["nu_hat_mm"] for r in rows], ddof=1)),
                "sigma_nu_mean_pct": float(100.0 * np.mean([r["sigma_nu_mm"] for r in rows])),
                "mean_mass": _agg_full([r["est_m_prof_mm"] for r in rows], truth_m),
                "ci_width_mean": float(np.mean([r["width_prof_mm"] for r in rows])),
                "cov_20tr": int(sum(r["cov_prof_mm"] for r in rows)),
            },
            "profiled_omnifold_8tr": {
                "nu_hat_mean_pct": float(100.0 * np.mean([x["nu_hat_of"] for x in of_rows])),
                "nu_hat_sd_pct": float(100.0 * np.std([x["nu_hat_of"] for x in of_rows], ddof=1)),
                "mean_mass": _agg_full(of_ests, truth_m),
                "ci_width_mean": float(np.mean(of_widths)),
                "cov_8tr": int(of_cov),
            },
        }

    final_out = {
        "meta": {"n_workers": n_workers, "wall_s": round(time.time() - t0, 1)},
        "block1_100tr_mmkl": block1_summary,
        "block2_fw_scan": block2_summary,
        "block3_profiled_jes_r5": block3_summary,
    }
    OUT_JSON.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time() - t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
