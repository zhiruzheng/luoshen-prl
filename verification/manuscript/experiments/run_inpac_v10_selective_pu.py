# -*- coding: utf-8 -*-
"""V10 Master Selective Detector Resimulation Audit (Zero Extra Geant4 Showers).

Closes ALL Phase 1-4 evaluations, P0-1 through P0-5 audit items, and 4 robustness checks:
  - Exact HepMC-ID uniqueness & zero-overlap audit (26,497 = 2,000 pilot + 24,497 blind unique HepMC).
  - Block 1 (Phase 1): Exact 4-strategy orthogonal variance audit (Single, PU-only, Shower-only, Full)
    across all 40 Geant4 benchmarks with 1,000-bootstrap event-clustered 95% CIs and zero-remainder check.
  - Block 2 (Phase 2): Matched m=12k unique-event 4-strategy finite-sample certification across
    mu in {0, 40, 140, 200} (including exact mu=0 negative control: PU-only == Single to 0.00%!),
    comparing BOTH fixed shared bridge AND independently trained bridges, with explicit 4-component
    width decomposition (W_res, W_MC, W_data, W_total).
  - Block 3 (Phase 3 & 4): 100-trial unified-seed equal-G4 & equal-CPU showdown across cost ratios
    c = C_B/C_S in {0, 0.10, 0.25, 0.50} (PU12k [50% G4], PU16k [c=0.50], PU20k [c=0.25],
    PU22k [c=0.10], PU24k [equal G4]), paired d_i = (W_PU - W_Full)/W_Full with 95% CIs & win rates,
    strictly separated per-strategy coverage (R1/R3 at B=0.376, R4 estimation at B=0.465),
    BOTH one-sided and two-sided 95% CL R4 exclusion frequencies /100, plus zero-overlap 2-fold
    independent-pool (12kA vs 12kB) check at 12k/6k budget.
  - Block 4 (Robustness 3 & 4): MinBias library (2k/10kA/10kB/20k) PU-only sensitivity +
    R5 (+2.5% JES plug-in & betting-CRN D_max=1.0) PU-only stress test.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = Path(os.environ.get("LUOSHEN_G4_RUN_ROOT", str(REPO_ROOT / "data" / "geant4_fullsim")))
MERGED_DIR = RUN_ROOT / "merged_npz"
OUT_JSON = Path(os.environ.get("LUOSHEN_V10_OUT_JSON", str(REPO_ROOT / "reruns" / "v10_guarded.json")))

for _p in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if os.environ.get("LUOSHEN_CORE_DIR"):
    sys.path.insert(0, os.environ["LUOSHEN_CORE_DIR"])

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
)
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs
from luoshen_checks import (validate_shard, validate_record, validate_chunks, cache_digest,
                            require, load_cache, audit_pools, calibrate_crn, write_json)
from run_inpac_v9_geant4_closure import absorbing_design_mats, df_extract_6d, safe_g_range, r5_guard

OBS_ALL = ["mean_mass", "mean_mSD", "W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth"]
OBS_CERT = ["mean_mSD", "mean_mass", "W_2D_smooth", "W_2D_mSD_smooth"]
B_QCD = 0.376
B_R4_EST = 0.465
N_PILOT = 2000

_G = {}


def _paired_ci_stats(arr_a: np.ndarray, arr_b: np.ndarray) -> dict:
    """Paired relative difference d_i = (A_i - B_i) / B_i with mean, SD, 95% CI, and win rate."""
    d = 100.0 * (arr_a - arr_b) / np.maximum(arr_b, 1e-12)
    abs_d = arr_a - arr_b
    n = len(d)
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(n, 1))
    return {
        "mean_rel_pct": mu,
        "sd_rel_pct": sd,
        "se_rel_pct": float(se),
        "ci95_rel_pct": [float(mu - 1.96 * se), float(mu + 1.96 * se)],
        "mean_abs_diff": float(np.mean(abs_d)),
        "wins_a_lt_b": int(np.sum(arr_a < arr_b)),
        "n": int(n),
    }


def _four_comp_from_cert(cert_dict: dict, sc: float, B: float, r_sq_est: float, gq_ev: np.ndarray, eps2: float = 0.0) -> dict:
    """Explicit width decomposition matching V9/SM convention: W_res, W_data, W_MC_bet, W_total."""
    lo = max(0.0, cert_dict[0.05]["lo"]) * sc
    hi = min(1.0, cert_dict[0.05]["hi"]) * sc
    w_tot = hi - lo
    w_res = 2.0 * B * np.sqrt(max(r_sq_est, 0.0)) * sc
    w_data = 2.0 * 1.959964 * float(np.std(gq_ev, ddof=1) / np.sqrt(len(gq_ev))) * sc
    w_mc = max(0.0, w_tot - w_res - w_data) if eps2 == 0.0 else max(0.0, w_tot - w_res - w_data)
    return {"w_tot": float(w_tot), "w_res": float(w_res), "w_data": float(w_data), "w_mc_bet": float(w_mc)}


# =============================================================================
# BLOCK 1 (Phase 1): Exact 4-Strategy Orthogonal Variance Audit (40 Benchmarks)
# =============================================================================
def run_block1_phase1_fourway():
    nom = _G["nom"]
    X = nom["X"].astype(np.float64)
    n_tot = len(X)
    # Exact V9 split: [0:2000] pilot, [2000:6000] ANOVA bridge train, [6000:] 20,497 eval
    tr_sl = slice(N_PILOT, N_PILOT + 4000)
    ev_sl = slice(N_PILOT + 4000, None)
    n_ev = n_tot - (N_PILOT + 4000)

    out = {"n_eval": int(n_ev), "max_vsb_identity_err": 0.0, "benchmarks": {}}
    rng_b = np.random.default_rng(20261219)
    n_boot = 1000
    b_idx = rng_b.integers(0, n_ev, size=(n_boot, n_ev))

    for det, jc in (("pf", "p"), ("calo", "c")):
        for mu in (0, 40, 140, 200):
            Y11 = nom[f"{jc}{mu}_1"].astype(np.float64); H11 = nom[f"{jc}{mu}_1_has"]
            if mu == 0:
                # At mu=0 there is no pileup: R12 === R11, R21 === R22 identically!
                Y22 = nom[f"{jc}0_2"].astype(np.float64); H22 = nom[f"{jc}0_2_has"]
                Y12, H12 = Y11, H11
                Y21, H21 = Y22, H22
            else:
                Y22 = nom[f"{jc}{mu}_ind"].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"]
                Y12 = nom[f"{jc}{mu}_fhs"].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"]
                Y21 = nom[f"{jc}{mu}_fpu"].astype(np.float64); H21 = nom[f"{jc}{mu}_fpu_has"]

            sd_y = np.maximum(np.std(Y11[tr_sl][H11[tr_sl]], axis=0), 1e-3)
            fam = C2FlatAdditiveSpline.create(Y11[tr_sl][H11[tr_sl]], sd_y=sd_y)
            A1t, A1d, A2d = absorbing_design_mats(fam, Y11[tr_sl], H11[tr_sl], True)
            A2t, _, _ = absorbing_design_mats(fam, Y22[tr_sl], H22[tr_sl], False)
            gram2 = fam.precompute_training_gram_k2(A1t, A2t, A1d, A2d)
            A11e, _, _ = absorbing_design_mats(fam, Y11[ev_sl], H11[ev_sl], False)
            A12e, _, _ = absorbing_design_mats(fam, Y12[ev_sl], H12[ev_sl], False)
            A21e, _, _ = absorbing_design_mats(fam, Y21[ev_sl], H21[ev_sl], False)
            A22e, _, _ = absorbing_design_mats(fam, Y22[ev_sl], H22[ev_sl], False)

            for obs in OBS_ALL:
                h_all, sc, _ = eval_obs(X, obs)
                br = fam.fit_paired_bridge(
                    h_all[tr_sl], A1t, A2t, A1t, A1d, gram2,
                    B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero",
                    m_cert=n_ev, nQ_cert=6000, alpha=0.05,
                )
                w = br["w"]
                he = h_all[ev_sl] * sc
                R11 = he - (A11e @ w) * sc
                R12 = he - (A12e @ w) * sc
                R21 = he - (A21e @ w) * sc
                R22 = he - (A22e @ w) * sc

                m1_i = 0.25 * (R11**2 + R12**2 + R21**2 + R22**2)
                mpu_i = 0.5 * (R11 * R12 + R21 * R22)
                msh_i = 0.5 * (R11 * R21 + R12 * R22)
                ma_i = 0.5 * (R11 * R22 + R12 * R21)
                d2_i = 0.25 * (R11 - R12 - R21 + R22) ** 2

                M1 = float(np.mean(m1_i))
                Mpu = float(np.mean(mpu_i))
                Msh = float(np.mean(msh_i))
                A = float(np.mean(ma_i))
                VS = Mpu - A
                VB = Msh - A
                VSB = M1 - Mpu - Msh + A
                VSB_d = float(np.mean(d2_i))
                err = abs(VSB - VSB_d)
                out["max_vsb_identity_err"] = max(out["max_vsb_identity_err"], float(err))

                Vtot = M1 - A
                noise_ret_pu = 100.0 * (M1 - Mpu) / max(Vtot, 1e-12) if mu > 0 else 0.0
                noise_ret_sh = 100.0 * (M1 - Msh) / max(Vtot, 1e-12)
                G_full = 100.0 * (1.0 - np.sqrt(max(A, 0.0) / max(M1, 1e-12)))
                G_pu = 100.0 * (1.0 - np.sqrt(max(Mpu, 0.0) / max(M1, 1e-12))) if mu > 0 else 0.0
                G_sh = 100.0 * (1.0 - np.sqrt(max(Msh, 0.0) / max(M1, 1e-12)))
                eta_pu = 100.0 * G_pu / max(G_full, 1e-12) if mu > 0 else 0.0

                # Event-clustered bootstrap 95% CIs on noise_ret_pu and eta_pu
                if mu > 0:
                    bm1 = m1_i[b_idx].mean(axis=1)
                    bmp = mpu_i[b_idx].mean(axis=1)
                    bma = ma_i[b_idx].mean(axis=1)
                    bnr = 100.0 * (bm1 - bmp) / np.maximum(bm1 - bma, 1e-12)
                    bgf = 1.0 - np.sqrt(np.maximum(bma, 0.0) / np.maximum(bm1, 1e-12))
                    bgp = 1.0 - np.sqrt(np.maximum(bmp, 0.0) / np.maximum(bm1, 1e-12))
                    beta_pu = 100.0 * bgp / np.maximum(bgf, 1e-12)
                    nr_ci = [float(np.percentile(bnr, 2.5)), float(np.percentile(bnr, 97.5))]
                    eta_ci = [float(np.percentile(beta_pu, 2.5)), float(np.percentile(beta_pu, 97.5))]
                else:
                    nr_ci, eta_ci = [0.0, 0.0], [0.0, 0.0]

                out["benchmarks"][f"{det}_mu{mu}_{obs}"] = {
                    "M_single": M1,
                    "M_pu_pct": 100.0 * Mpu / M1,
                    "M_shower_pct": 100.0 * Msh / M1,
                    "A_pct": 100.0 * A / M1,
                    "VS_pct": 100.0 * VS / M1,
                    "VB_pct": 100.0 * VB / M1,
                    "VSB_pct": 100.0 * VSB / M1,
                    "noise_ret_pu_pct": float(noise_ret_pu),
                    "noise_ret_pu_ci": nr_ci,
                    "noise_ret_sh_pct": float(noise_ret_sh),
                    "G_pu_asymp_pct": float(G_pu),
                    "G_sh_asymp_pct": float(G_sh),
                    "G_full_asymp_pct": float(G_full),
                    "eta_pu_asymp_pct": float(eta_pu),
                    "eta_pu_asymp_ci": eta_ci,
                }
    print(f"[BLOCK 1 DONE] 40 benchmarks, max |VSB_anova - E[D^2]/4| = {out['max_vsb_identity_err']:.2e}", flush=True)
    return out


# =============================================================================
# BLOCK 2 (Phase 2): Matched m=12k 4-Strategy Orthogonal Cert + PU0 Neg Control
# =============================================================================
def _run_block2_combo(task):
    det, mu = task
    jc = "p" if det == "pf" else "c"
    nom, r1d, r3d, zwd = _G["nom"], _G["r1"], _G["r3"], _G["zw"]
    sl = slice(N_PILOT, None)
    X_nom = nom["X"][sl].astype(np.float64)
    Y11 = nom[f"{jc}{mu}_1"][sl].astype(np.float64); H11 = nom[f"{jc}{mu}_1_has"][sl]
    if mu == 0:
        Y22 = nom[f"{jc}0_2"][sl].astype(np.float64); H22 = nom[f"{jc}0_2_has"][sl]
        Y12, H12 = Y11, H11
        Y21, H21 = Y22, H22
    else:
        Y22 = nom[f"{jc}{mu}_ind"][sl].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"][sl]
        Y12 = nom[f"{jc}{mu}_fhs"][sl].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"][sl]
        Y21 = nom[f"{jc}{mu}_fpu"][sl].astype(np.float64); H21 = nom[f"{jc}{mu}_fpu_has"][sl]

    n_pool = len(X_nom)
    X_r1 = r1d["X"].astype(np.float64); Y_r1 = r1d[f"{jc}{mu}_1"].astype(np.float64); H_r1 = r1d[f"{jc}{mu}_1_has"]

    n_trials = 20
    # Strategies at matched m=12k: single12k, pu12k, shower12k, full12k (both fixed-bridge and indep-bridge)
    st_names = ["single_12k", "pu_12k", "shower_12k", "full_12k"]
    rec = {
        obs: {
            mode: {st: {"w": [], "w_res": [], "w_mc": [], "w_data": [], "cov": 0} for st in st_names}
            for mode in ("fixed_bridge", "indep_bridge")
        }
        for obs in OBS_CERT
    }
    truths_r1 = {}
    for obs in OBS_CERT:
        h1, sc, _ = eval_obs(X_r1, obs)
        truths_r1[obs] = (float(h1.mean() * sc), float(sc))

    for t in range(n_trials):
        rng = np.random.default_rng(110000 + 1000 * mu + (0 if det == "pf" else 500) + 137 * t)
        perm = rng.permutation(n_pool)
        idx12 = perm[:12000]
        tr12, ev12 = idx12[:3000], idx12[3000:]
        if not (len(np.intersect1d(tr12, ev12)) == 0):
            raise ValueError('invariant violated: len(np.intersect1d(tr12, ev12)) == 0')

        nq = 6000
        iq1 = rng.choice(len(X_r1), size=nq, replace=False)
        Yq, Hq = Y_r1[iq1], H_r1[iq1]
        n_trq = nq // 4
        n_ceq = nq - n_trq

        sd_y = np.maximum(np.std(Y11[tr12][H11[tr12]], axis=0), 1e-3)
        fam = C2FlatAdditiveSpline.create(Y11[tr12][H11[tr12]], sd_y=sd_y)

        A11t, A11d, A11d2 = absorbing_design_mats(fam, Y11[tr12], H11[tr12], True)
        A12t, _, _ = absorbing_design_mats(fam, Y12[tr12], H12[tr12], False)
        A21t, _, _ = absorbing_design_mats(fam, Y21[tr12], H21[tr12], False)
        A22t, _, _ = absorbing_design_mats(fam, Y22[tr12], H22[tr12], False)
        A11c, _, _ = absorbing_design_mats(fam, Y11[ev12], H11[ev12], False)
        A12c, _, _ = absorbing_design_mats(fam, Y12[ev12], H12[ev12], False)
        A21c, _, _ = absorbing_design_mats(fam, Y21[ev12], H21[ev12], False)
        A22c, _, _ = absorbing_design_mats(fam, Y22[ev12], H22[ev12], False)

        A0_qt, A1_qt, _ = absorbing_design_mats(fam, Yq[:n_trq], Hq[:n_trq], True)
        A0_qc, A1_qc, _ = absorbing_design_mats(fam, Yq[n_trq:], Hq[n_trq:], True)

        g_s1 = fam.precompute_training_gram_k1(A11t, A11d, A11d2)
        g_pu = fam.precompute_training_gram_k2(A11t, A12t, A11d, A11d2)
        g_sh = fam.precompute_training_gram_k2(A11t, A21t, A11d, A11d2)
        g_fu = fam.precompute_training_gram_k2(A11t, A22t, A11d, A11d2)

        for obs in OBS_CERT:
            h_all, sc, _ = eval_obs(X_nom, obs)
            th_r1, _ = truths_r1[obs]
            ht, he = h_all[tr12], h_all[ev12]

            # Shared frozen bridge trained on Single-12k (identical bridge across all 4 strategies!)
            br_shared = fam.fit_s1_bridge(ht, A11t, A0_qt, A1_qt, g_s1, B=B_QCD, eps1=0.0, eps2=0.0,
                                          transport_mode="zero", m_cert=len(ev12), nQ_cert=n_ceq, alpha=0.05)

            # Independent bridges trained strictly on each strategy's allowed view(s)
            br_map_indep = {
                "single_12k": br_shared,
                "pu_12k": br_shared if mu == 0 else fam.fit_paired_bridge(ht, A11t, A12t, A0_qt, A1_qt, g_pu, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=len(ev12), nQ_cert=n_ceq, alpha=0.05),
                "shower_12k": fam.fit_paired_bridge(ht, A11t, A21t, A0_qt, A1_qt, g_sh, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=len(ev12), nQ_cert=n_ceq, alpha=0.05),
                "full_12k": fam.fit_paired_bridge(ht, A11t, A22t, A0_qt, A1_qt, g_fu, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=len(ev12), nQ_cert=n_ceq, alpha=0.05),
            }

            pair_views = {
                "single_12k": (None, None),
                "pu_12k": (A12t, A12c),
                "shower_12k": (A21t, A21c),
                "full_12k": (A22t, A22c),
            }

            for mode in ("fixed_bridge", "indep_bridge"):
                for st in st_names:
                    br = br_shared if mode == "fixed_bridge" else br_map_indep[st]
                    g1t, g1c = A11t @ br["w"], A11c @ br["w"]
                    gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br["w"])
                    gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br["w"])
                    gr = safe_g_range(br["g_range"])
                    if st == "single_12k" or (st == "pu_12k" and mu == 0):
                        # At mu=0, R11 === R12 identically -> single-draw certifier (exact negative control!)
                        c = certify_archival_s1_coupled(
                            "chi2_zeroslack", he, g1c, gqc, gsq_c, ht, g1t, gqt, gsq_t,
                            gr, 0.0, 0.0, B_QCD, 0.0, 0.0, transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
                        )
                        rsq = float(np.mean((he - g1c) ** 2))
                    else:
                        A2t_s, A2c_s = pair_views[st]
                        g2t, g2c = A2t_s @ br["w"], A2c_s @ br["w"]
                        c = certify_unified_k2(
                            "chi2_zeroslack", X_nom[ev12], he, g1c, g2c, gqc, gsq_c,
                            X_nom[tr12], ht, g1t, g2t, gqt, gsq_t,
                            gr, 0.0, 0.0, B_QCD, 0.0, 0.0, transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
                        )
                        rsq = float(np.mean((he - g1c) * (he - g2c)))
                    fc = _four_comp_from_cert(c, sc, B_QCD, rsq, gqc)
                    lo, hi = max(0.0, c[0.05]["lo"]) * sc, min(1.0, c[0.05]["hi"]) * sc
                    r_slot = rec[obs][mode][st]
                    r_slot["w"].append(fc["w_tot"])
                    r_slot["w_res"].append(fc["w_res"])
                    r_slot["w_mc"].append(fc["w_mc_bet"])
                    r_slot["w_data"].append(fc["w_data"])
                    if lo <= th_r1 <= hi:
                        r_slot["cov"] += 1

    res = {"det": det, "mu": mu, "by_obs": {}}
    for obs in OBS_CERT:
        res["by_obs"][obs] = {}
        for mode in ("fixed_bridge", "indep_bridge"):
            mblk = {}
            ws1 = np.array(rec[obs][mode]["single_12k"]["w"])
            wpu = np.array(rec[obs][mode]["pu_12k"]["w"])
            wsh = np.array(rec[obs][mode]["shower_12k"]["w"])
            wfu = np.array(rec[obs][mode]["full_12k"]["w"])
            for st, arr in (("single_12k", ws1), ("pu_12k", wpu), ("shower_12k", wsh), ("full_12k", wfu)):
                slot = rec[obs][mode][st]
                mblk[st] = {
                    "w_mean": float(arr.mean()),
                    "w_sd": float(arr.std(ddof=1)),
                    "w_res_mean": float(np.mean(slot["w_res"])),
                    "w_mc_mean": float(np.mean(slot["w_mc"])),
                    "w_data_mean": float(np.mean(slot["w_data"])),
                    "vs_single12k_pct": float(100.0 * (arr.mean() - ws1.mean()) / ws1.mean()),
                    "cov": int(slot["cov"]),
                }
            denom = ws1.mean() - wfu.mean()
            mblk["eta_cert_pu_pct"] = float(100.0 * (ws1.mean() - wpu.mean()) / denom) if abs(denom) > 1e-9 else 0.0
            mblk["eta_cert_sh_pct"] = float(100.0 * (ws1.mean() - wsh.mean()) / denom) if abs(denom) > 1e-9 else 0.0
            mblk["abs_diff_pu_minus_full"] = float(wpu.mean() - wfu.mean())
            res["by_obs"][obs][mode] = mblk
    print(f"  [BLOCK 2] DONE {det} mu={mu}", flush=True)
    return res


# =============================================================================
# BLOCK 3 (Phase 3 & 4): 100-Trial Unified Equal-G4 & Equal-CPU Showdown + P0-1..5
# =============================================================================
def _run_block3_chunk(task):
    det, mu, t_start, t_end = task
    jc = "p" if det == "pf" else "c"
    nom, r1d, r3d, zwd = _G["nom"], _G["r1"], _G["r3"], _G["zw"]
    sl = slice(N_PILOT, None)
    X_nom = nom["X"][sl].astype(np.float64)
    Y11 = nom[f"{jc}{mu}_1"][sl].astype(np.float64);   H11 = nom[f"{jc}{mu}_1_has"][sl]
    Y22 = nom[f"{jc}{mu}_ind"][sl].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"][sl]
    Y12 = nom[f"{jc}{mu}_fhs"][sl].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"][sl]
    n_pool = len(X_nom)
    if not (n_pool >= 24000):
        raise ValueError(f'Need >=24000 unique blind HepMC events, got {n_pool}')

    X_r1 = r1d["X"].astype(np.float64); Y_r1 = r1d[f"{jc}{mu}_1"].astype(np.float64); H_r1 = r1d[f"{jc}{mu}_1_has"]
    X_r3 = r3d["X"].astype(np.float64); Y_r3 = r3d[f"{jc}{mu}_1"].astype(np.float64); H_r3 = r3d[f"{jc}{mu}_1_has"]
    X_zw = zwd["X"].astype(np.float64); Y_zw = zwd[f"{jc}{mu}_1"].astype(np.float64); H_zw = zwd[f"{jc}{mu}_1_has"]

    # 11 strategies covering exact cost ratios c = C_B/C_S in {0, c_meas(mu), 0.10, 0.25, 0.50, 1.00} + half-G4!
    # Exact equal-CPU formula: m_pu*(1 + 2c) = 12k*(2 + 2c) => m_pu = 24k*(1 + c)/(1 + 2c):
    #   c=1.00 -> 16k, c=0.50 -> 18k, c=0.25 -> 20k, c=0.10 -> 22k, c=0 -> 24k
    # Floor the calculated event budget before allocation.
    m_eq_det, m_eq_tot = cost_budget(mu)
    pu_specs = [
        ("pu_12k", 12000),
        ("pu_16k", 16000),
        ("pu_18k", 18000),
        ("pu_20k", 20000),
        ("pu_22k", 22000),
        ("pu_eqtot", m_eq_tot),
        ("pu_eqcpu", m_eq_det),
        ("pu_24k", 24000),
    ]
    methods = ["k1_24k", "flci_24k", "full_12k"] + [nm for nm, _ in pu_specs]
    # Regimes: r1 (B=0.376 null), r3 (B=0.376 HW7 null), r4_est (B=0.465 estimation cov), r4_excl (B=0.376 alt power)
    regs = ("r1", "r3", "r4_est", "r4_excl")
    rec = {
        obs: {reg: {m: {"w": [], "paired": [], "cov": 0, "excl_1s": 0, "excl_2s": 0} for m in methods} for reg in regs}
        for obs in OBS_CERT
    }
    truths = {}
    for obs in OBS_CERT:
        h1, sc, _ = eval_obs(X_r1, obs)
        h3, _, _ = eval_obs(X_r3, obs)
        hw, _, _ = eval_obs(X_zw, obs)
        t1, t3, t4 = float(h1.mean() * sc), float(h3.mean() * sc), float((0.85 * h1.mean() + 0.15 * hw.mean()) * sc)
        truths[obs] = {"r1": t1, "r3": t3, "r4_est": t4, "r4_excl": t4, "py8": t1}

    for t in range(t_start, t_end):
        rng = np.random.default_rng(220000 + 1000 * mu + (0 if det == "pf" else 500) + 173 * t)
        perm = rng.permutation(n_pool)
        # Strict uniqueness verification on first trial
        if t == 0:
            if not (len(np.unique(perm[:24000])) == 24000):
                raise ValueError('invariant violated: len(np.unique(perm[:24000])) == 24000')

        splits = {}
        for _, m_sz in pu_specs:
            idx = perm[:m_sz]
            ntr = m_sz // 4
            splits[m_sz] = (idx[:ntr], idx[ntr:])

        nq = 6000
        iq1 = rng.choice(len(X_r1), size=nq, replace=False)
        iq3 = rng.choice(len(X_r3), size=nq, replace=False)
        iq4_q = rng.choice(len(X_r1), size=5100, replace=False)
        iq4_w = rng.choice(len(X_zw), size=900, replace=False)
        p4 = rng.permutation(nq)
        Yr4 = np.vstack([Y_r1[iq4_q], Y_zw[iq4_w]])[p4]
        Hr4 = np.concatenate([H_r1[iq4_q], H_zw[iq4_w]])[p4]

        tr12, ev12 = splits[12000]
        sd_y = np.maximum(np.std(Y11[tr12][H11[tr12]], axis=0), 1e-3)
        fam = C2FlatAdditiveSpline.create(Y11[tr12][H11[tr12]], sd_y=sd_y)

        # Precompute full 24k design matrices ONCE per trial (subset via slice!)
        idx24 = perm[:24000]
        A11_all, A11d_all, A11d2_all = absorbing_design_mats(fam, Y11[idx24], H11[idx24], True)
        A12_all, _, _ = absorbing_design_mats(fam, Y12[idx24], H12[idx24], False)
        A22_12, _, _ = absorbing_design_mats(fam, Y22[idx24[:12000]], H22[idx24[:12000]], False)

        # Helper slices inside idx24 (since splits[m_sz] = idx24[:m_sz//4], idx24[m_sz//4:m_sz])
        def slice_A(m_sz):
            ntr = m_sz // 4
            a1t = A11_all[:ntr]
            a1d = [a[:ntr] for a in A11d_all] if isinstance(A11d_all, list) else A11d_all[:ntr]
            a1d2 = [a[:ntr] for a in A11d2_all] if isinstance(A11d2_all, list) else A11d2_all[:ntr]
            a1c = A11_all[ntr:m_sz]
            a2t = A12_all[:ntr]
            a2c = A12_all[ntr:m_sz]
            return a1t, a1d, a1d2, a1c, a2t, a2c

        grams_pu = {}
        for _, m_sz in pu_specs:
            a1t, a1d, a1d2, _, a2t, _ = slice_A(m_sz)
            grams_pu[m_sz] = fam.precompute_training_gram_k2(a1t, a2t, a1d, a1d2)

        a1t_24, a1d_24, a1d2_24, a1c_24, _, _ = slice_A(24000)
        gram_k1 = fam.precompute_training_gram_k1(a1t_24, a1d_24, a1d2_24)
        a1t_12, a1d_12, a1d2_12, a1c_12, _, _ = slice_A(12000)
        gram_full = fam.precompute_training_gram_k2(a1t_12, A22_12[:3000], a1d_12, a1d2_12)

        n_trq = nq // 4
        n_ceq = nq - n_trq
        tgt_mats = {}
        for tkey, (Yq, Hq) in (("r1", (Y_r1[iq1], H_r1[iq1])), ("r3", (Y_r3[iq3], H_r3[iq3])), ("r4", (Yr4, Hr4))):
            A0_qt, A1_qt, _ = absorbing_design_mats(fam, Yq[:n_trq], Hq[:n_trq], True)
            A0_qc, A1_qc, _ = absorbing_design_mats(fam, Yq[n_trq:], Hq[n_trq:], True)
            tgt_mats[tkey] = (A0_qt, A1_qt, A0_qc, A1_qc)

        X24 = X_nom[idx24]

        def run_pair_cert(m_sz, A1t, A2t, A1c, A2c, gram, h24, sc, B_use, A0_qt, A1_qt, A0_qc, A1_qc, alphas_u):
            ntr = m_sz // 4
            ht, he = h24[:ntr], h24[ntr:m_sz]
            br = fam.fit_paired_bridge(ht, A1t, A2t, A0_qt, A1_qt, gram, B=B_use, eps1=0.0, eps2=0.0,
                                       transport_mode="zero", m_cert=m_sz - ntr, nQ_cert=n_ceq, alpha=0.05)
            g1t, g2t = A1t @ br["w"], A2t @ br["w"]
            g1c, g2c = A1c @ br["w"], A2c @ br["w"]
            gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br["w"])
            gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br["w"])
            gr = safe_g_range(br["g_range"])
            c2 = certify_unified_k2(
                "chi2_zeroslack", X24[ntr:m_sz], he, g1c, g2c, gqc, gsq_c,
                X24[:ntr], ht, g1t, g2t, gqt, gsq_t,
                gr, 0.0, 0.0, B_use, 0.0, 0.0, transport_mode="zero", alphas=alphas_u, h_bounds=(0.0, 1.0),
            )
            lo2 = max(0.0, c2[0.05]["lo"]) * sc
            hi2 = min(1.0, c2[0.05]["hi"]) * sc
            lo1s = max(0.0, c2[0.10]["lo"]) * sc if 0.10 in alphas_u else lo2
            return lo2, hi2, lo1s

        for obs in OBS_CERT:
            h24, sc, _ = eval_obs(X24, obs)
            th_py8 = truths[obs]["py8"]

            for reg, tkey, B_use, alphas_u in (
                ("r1", "r1", B_QCD, (0.05,)),
                ("r3", "r3", B_QCD, (0.05,)),
                ("r4_est", "r4", B_R4_EST, (0.05,)),
                ("r4_excl", "r4", B_QCD, (0.05, 0.10)),
            ):
                A0_qt, A1_qt, A0_qc, A1_qc = tgt_mats[tkey]
                th = truths[obs][reg]

                # k=1 + split FLCI (24k)
                br1 = fam.fit_s1_bridge(h24[:6000], a1t_24, A0_qt, A1_qt, gram_k1, B=B_use, eps1=0.0, eps2=0.0,
                                        transport_mode="zero", m_cert=18000, nQ_cert=n_ceq, alpha=0.05)
                gs1t, gs1c = a1t_24 @ br1["w"], a1c_24 @ br1["w"]
                gq1t, gsq1t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
                gq1c, gsq1c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
                gr1 = safe_g_range(br1["g_range"])
                c1 = certify_archival_s1_coupled(
                    "chi2_zeroslack", h24[6000:24000], gs1c, gq1c, gsq1c,
                    h24[:6000], gs1t, gq1t, gsq1t,
                    gr1, 0.0, 0.0, B_use, 0.0, 0.0, transport_mode="zero", alphas=alphas_u, h_bounds=(0.0, 1.0),
                )
                lo1, hi1 = max(0.0, c1[0.05]["lo"]) * sc, min(1.0, c1[0.05]["hi"]) * sc
                lo1_1s = max(0.0, c1[0.10]["lo"]) * sc if 0.10 in alphas_u else lo1

                r_fl = h24[6000:24000] - gs1c
                mu_fl = float(np.mean(r_fl) + np.mean(gq1c))
                se_fl = float(np.sqrt(np.var(r_fl, ddof=1) / len(r_fl) + np.var(gq1c, ddof=1) / len(gq1c)))
                b_fl = B_use * float(np.std(r_fl, ddof=1))
                hw_fl = float(ak_cv(b_fl / max(se_fl, 1e-12), 0.05) * se_fl)
                lof, hif = max(0.0, mu_fl - hw_fl) * sc, min(1.0, mu_fl + hw_fl) * sc
                lof_1s = max(0.0, mu_fl - (b_fl + 1.6448536 * se_fl)) * sc

                res_t = {
                    "k1_24k": (lo1, hi1, lo1_1s),
                    "flci_24k": (lof, hif, lof_1s),
                    "full_12k": run_pair_cert(12000, a1t_12, A22_12[:3000], a1c_12, A22_12[3000:12000], gram_full, h24, sc, B_use, A0_qt, A1_qt, A0_qc, A1_qc, alphas_u),
                }
                for m_name, m_sz in pu_specs:
                    a1t, _, _, a1c, a2t, a2c = slice_A(m_sz)
                    res_t[m_name] = run_pair_cert(m_sz, a1t, a2t, a1c, a2c, grams_pu[m_sz], h24, sc, B_use, A0_qt, A1_qt, A0_qc, A1_qc, alphas_u)

                for m, (lo, hi, lo1s) in res_t.items():
                    sl_r = rec[obs][reg][m]
                    sl_r["w"].append(hi - lo)
                    if lo <= th <= hi:
                        sl_r["cov"] += 1
                    if reg == "r4_excl":
                        sl_r["paired"].append([int(t), float(lo1s-th_py8), float(lo),
                                               float(hi), float(th_py8), float(th)])
                        if lo1s > th_py8:
                            sl_r["excl_1s"] += 1
                        if th_py8 < lo or th_py8 > hi:
                            sl_r["excl_2s"] += 1

    # Also run zero-overlap 2-fold independent-pool check on first chunk only (Pool A: [0:12000] vs Pool B: [12000:24000])
    disjoint_folds = {}
    if t_start == 0:
        for obs in ("mean_mSD", "mean_mass"):
            fold_res = []
            for f_i, f_sl in enumerate((slice(0, 12000), slice(12000, 24000))):
                Xf = X_nom[f_sl]
                Y11f, H11f = Y11[f_sl], H11[f_sl]
                Y12f, H12f = Y12[f_sl], H12[f_sl]
                Y22f, H22f = Y22[f_sl], H22[f_sl]
                rng_f = np.random.default_rng(77000 + mu * 10 + f_i)
                iq = rng_f.choice(len(X_r1), size=6000, replace=False)
                Yq, Hq = Y_r1[iq], H_r1[iq]
                sd_y = np.maximum(np.std(Y11f[:1500][H11f[:1500]], axis=0), 1e-3)
                fam = C2FlatAdditiveSpline.create(Y11f[:1500][H11f[:1500]], sd_y=sd_y)
                A11f, A11df, A11d2f = absorbing_design_mats(fam, Y11f, H11f, True)
                A12f, _, _ = absorbing_design_mats(fam, Y12f, H12f, False)
                A22f, _, _ = absorbing_design_mats(fam, Y22f[:6000], H22f[:6000], False)
                Aqt, A1qt, _ = absorbing_design_mats(fam, Yq[:1500], Hq[:1500], True)
                Aqc, A1qc, _ = absorbing_design_mats(fam, Yq[1500:], Hq[1500:], True)
                hf, sc, _ = eval_obs(Xf, obs)

                # 12k Single vs 12k PU-only vs 6k Full (strictly zero-overlap independent folds!)
                g1 = fam.precompute_training_gram_k1(A11f[:3000], [a[:3000] for a in A11df] if isinstance(A11df, list) else A11df[:3000], [a[:3000] for a in A11d2f] if isinstance(A11d2f, list) else A11d2f[:3000])
                gpu = fam.precompute_training_gram_k2(A11f[:3000], A12f[:3000], [a[:3000] for a in A11df] if isinstance(A11df, list) else A11df[:3000], [a[:3000] for a in A11d2f] if isinstance(A11d2f, list) else A11d2f[:3000])
                gfu = fam.precompute_training_gram_k2(A11f[:1500], A22f[:1500], [a[:1500] for a in A11df] if isinstance(A11df, list) else A11df[:1500], [a[:1500] for a in A11d2f] if isinstance(A11d2f, list) else A11d2f[:1500])

                br1 = fam.fit_s1_bridge(hf[:3000], A11f[:3000], Aqt, A1qt, g1, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=9000, nQ_cert=4500, alpha=0.05)
                gqt1, gsqt1 = fam.eval_val_and_grad_sq(Aqt, A1qt, br1["w"])
                gqc1, gsqc1 = fam.eval_val_and_grad_sq(Aqc, A1qc, br1["w"])
                c1 = certify_archival_s1_coupled("chi2_zeroslack", hf[3000:], A11f[3000:] @ br1["w"], gqc1, gsqc1, hf[:3000], A11f[:3000] @ br1["w"], gqt1, gsqt1, safe_g_range(br1["g_range"]), 0.0, 0.0, B_QCD, 0.0, 0.0, transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0))

                brp = fam.fit_paired_bridge(hf[:3000], A11f[:3000], A12f[:3000], Aqt, A1qt, gpu, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=9000, nQ_cert=4500, alpha=0.05)
                gqtp, gsqtp = fam.eval_val_and_grad_sq(Aqt, A1qt, brp["w"])
                gqcp, gsqcp = fam.eval_val_and_grad_sq(Aqc, A1qc, brp["w"])
                cp = certify_unified_k2("chi2_zeroslack", Xf[3000:], hf[3000:], A11f[3000:] @ brp["w"], A12f[3000:] @ brp["w"], gqcp, gsqcp, Xf[:3000], hf[:3000], A11f[:3000] @ brp["w"], A12f[:3000] @ brp["w"], gqtp, gsqtp, safe_g_range(brp["g_range"]), 0.0, 0.0, B_QCD, 0.0, 0.0, transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0))

                brf = fam.fit_paired_bridge(hf[:1500], A11f[:1500], A22f[:1500], Aqt, A1qt, gfu, B=B_QCD, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=4500, nQ_cert=4500, alpha=0.05)
                gqtf, gsqtf = fam.eval_val_and_grad_sq(Aqt, A1qt, brf["w"])
                gqcf, gsqcf = fam.eval_val_and_grad_sq(Aqc, A1qc, brf["w"])
                cf = certify_unified_k2("chi2_zeroslack", Xf[1500:6000], hf[1500:6000], A11f[1500:6000] @ brf["w"], A22f[1500:6000] @ brf["w"], gqcf, gsqcf, Xf[:1500], hf[:1500], A11f[:1500] @ brf["w"], A22f[:1500] @ brf["w"], gqtf, gsqtf, safe_g_range(brf["g_range"]), 0.0, 0.0, B_QCD, 0.0, 0.0, transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0))

                fold_res.append({
                    "fold": f_i,
                    "w_k1_12k": float((min(1.0, c1[0.05]["hi"]) - max(0.0, c1[0.05]["lo"])) * sc),
                    "w_pu_12k": float((min(1.0, cp[0.05]["hi"]) - max(0.0, cp[0.05]["lo"])) * sc),
                    "w_full_6k": float((min(1.0, cf[0.05]["hi"]) - max(0.0, cf[0.05]["lo"])) * sc),
                })
            disjoint_folds[obs] = fold_res

    print(f"  [BLOCK 3 chunk] DONE {det} mu={mu} [{t_start}:{t_end}]", flush=True)
    return {"det": det, "mu": mu, "t_start": t_start, "t_end": t_end, "n_pool": int(n_pool), "rec": rec, "disjoint_folds": disjoint_folds}


def _merge_block3_chunks(chunk_list):
    methods = ["k1_24k", "flci_24k", "full_12k", "pu_12k", "pu_16k", "pu_18k", "pu_20k", "pu_22k", "pu_eqtot", "pu_eqcpu", "pu_24k"]
    regs = ("r1", "r3", "r4_est", "r4_excl")
    grouped = {}
    for ch in chunk_list:
        grouped.setdefault((ch["det"], ch["mu"]), []).append(ch)
    b3 = {}
    for (det, mu), chs in sorted(grouped.items()):
        chs.sort(key=lambda x: x["t_start"])
        validate_chunks(chs)
        n_pool = chs[0]["n_pool"]
        disjoint_folds = chs[0]["disjoint_folds"]
        rec = {
            obs: {reg: {m: {"w": [], "paired": [], "cov": 0, "excl_1s": 0, "excl_2s": 0} for m in methods} for reg in regs}
            for obs in OBS_CERT
        }
        for ch in chs:
            for obs in OBS_CERT:
                for reg in regs:
                    for m in methods:
                        dst = rec[obs][reg][m]
                        src = ch["rec"][obs][reg][m]
                        validate_record(src, ch, reg == "r4_excl")
                        dst["paired"].extend(src["paired"])
                        dst["w"].extend(src["w"])
                        dst["cov"] += src["cov"]
                        dst["excl_1s"] += src["excl_1s"]
                        dst["excl_2s"] += src["excl_2s"]
        n_trials = len(rec[OBS_CERT[0]]["r1"]["k1_24k"]["w"])
        out = {"det": det, "mu": mu, "n_trials": n_trials, "n_blind_rows": int(n_pool), "by_obs": {}, "disjoint_2fold_12k": disjoint_folds}
        for obs in OBS_CERT:
            out["by_obs"][obs] = {}
            for reg in regs:
                rblk = {}
                wk1 = np.array(rec[obs][reg]["k1_24k"]["w"])
                wfl = np.array(rec[obs][reg]["flci_24k"]["w"])
                wfu = np.array(rec[obs][reg]["full_12k"]["w"])
                for m in methods:
                    wm = np.array(rec[obs][reg][m]["w"])
                    slot = rec[obs][reg][m]
                    entry = {
                        "w_mean": float(wm.mean()),
                        "w_sd": float(wm.std(ddof=1)),
                        "vs_k1_pct": float(100.0 * (wm.mean() - wk1.mean()) / wk1.mean()),
                        "vs_flci_pct": float(100.0 * (wm.mean() - wfl.mean()) / wfl.mean()),
                        "paired_vs_full": _paired_ci_stats(wm, wfu),
                        "cov": int(slot["cov"]),
                        "excl_1s": int(slot["excl_1s"]),
                        "excl_2s": int(slot["excl_2s"]),
                    }
                    if m.startswith("pu_"):
                        denom = wk1.mean() - wfu.mean()
                        entry["eta_cert_vs_k1_pct"] = float(100.0 * (wk1.mean() - wm.mean()) / denom) if abs(denom) > 1e-9 else 0.0
                    if reg == "r4_excl":
                        pairs = np.asarray(slot["paired"])
                        full = np.asarray(rec[obs][reg]["full_12k"]["paired"])
                        require(np.array_equal(pairs[:, [0,4,5]], full[:, [0,4,5]]),
                                "different trial IDs, references or target thresholds")
                        margin, mf = pairs[:,1], full[:,1]
                        entry.update(
                            columns=["trial","margin_1s","lo_2s","hi_2s","ref","truth"],
                            paired=slot["paired"], mean_margin=float(margin.mean()),
                            mean_midpoint=float(pairs[:,2:4].mean()),
                            only_full=int(((mf>0)&(margin<=0)).sum()),
                            only_method=int(((margin>0)&(mf<=0)).sum()))
                    rblk[m] = entry
                out["by_obs"][obs][reg] = rblk
        b3[f"{det}_mu{mu}"] = out
    return b3


# =============================================================================
# BLOCK 4: MinBias Library (2k/10kA/10kB/20k) PU-Only + R5 (+2.5% JES) Stress
# =============================================================================
def _run_block4a_mblib():
    # 4A: MinBias library sensitivity on Stage A2 convergence shards
    mblib_pu = {}
    shard_dir = RUN_ROOT / "mblib_conv_shards"
    require(shard_dir.exists(), "missing minimum-bias sensitivity inputs")
    if shard_dir.exists():
        for lname in ("lib2k", "lib10kA", "lib10kB", "lib20k"):
            cdfs = [pd.read_csv(shard_dir / f"conv_{lname}_s{s}.tsv", sep="\t") for s in range(8)]
            cdf = pd.concat(cdfs, ignore_index=True)
            cd = cdf[(cdf["g_has"] == 1) & (cdf["g_pt"] >= 150.0)].reset_index(drop=True)
            m_g = cd["g_m"].to_numpy()
            msd_g = cd["g_msd"].to_numpy()
            ent = {"n_fid": int(len(cd))}
            for mu in (40, 140, 200):
                for jn, jc in (("pf", "p"), ("calo", "c")):
                    h11, Y11 = df_extract_6d(cd, f"{jc}{mu}_1")
                    h22, Y22 = df_extract_6d(cd, f"{jc}{mu}_ind")
                    h21, Y21 = df_extract_6d(cd, f"{jc}{mu}_fpu")
                    h12, Y12 = df_extract_6d(cd, f"{jc}{mu}_fhs")
                    for oname, tv, col_i in (("mJ", m_g, 0), ("mSD", msd_g, 3)):
                        R11 = tv - np.where(h11, Y11[:, col_i], 0.0)
                        R12 = tv - np.where(h12, Y12[:, col_i], 0.0)
                        R21 = tv - np.where(h21, Y21[:, col_i], 0.0)
                        R22 = tv - np.where(h22, Y22[:, col_i], 0.0)
                        M1 = float(0.25 * np.mean(R11**2 + R12**2 + R21**2 + R22**2))
                        Mpu = float(0.5 * np.mean(R11 * R12 + R21 * R22))
                        A = float(0.5 * np.mean(R11 * R22 + R12 * R21))
                        nr = 100.0 * (M1 - Mpu) / max(M1 - A, 1e-12)
                        ent[f"{jn}_mu{mu}_{oname}_noise_ret_pct"] = float(nr)
            mblib_pu[lname] = ent
    return mblib_pu


def _run_block4b_combo(task):
    det, mu = task
    jc = "p" if det == "pf" else "c"
    nom, r3d = _G["nom"], _G["r3"]
    sl = slice(N_PILOT, None)
    X_nom = nom["X"][sl].astype(np.float64)
    n_pool = len(X_nom)
    Y11 = nom[f"{jc}{mu}_1"][sl].astype(np.float64);   H11 = nom[f"{jc}{mu}_1_has"][sl]
    Y1j = nom[f"{jc}{mu}_j"][sl].astype(np.float64);   H1j = nom[f"{jc}{mu}_j_has"][sl]
    Y22 = nom[f"{jc}{mu}_ind"][sl].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"][sl]
    Y12 = nom[f"{jc}{mu}_fhs"][sl].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"][sl]
    X_r3 = r3d["X"].astype(np.float64)
    Y_r5 = r3d[f"{jc}{mu}_j"].astype(np.float64); H_r5 = r3d[f"{jc}{mu}_j_has"]

    r5_blk = {}
    for obs in ("mean_mSD", "mean_mass"):
        h_r3, sc, _ = eval_obs(X_r3, obs)
        th = float(h_r3.mean() * sc)
        modes = ("plug", "bet1", "bet1_guard")
        mnames = ("k1_24k", "full_12k", "pu_12k", "pu_24k")
        rec = {md: {m: {"w": [], "cov": 0, "zeros": 0} for m in mnames} for md in modes}

        for t in range(20):
            rng = np.random.default_rng(330000 + 1000 * mu + (0 if det == "pf" else 500) + 137 * t)
            perm = rng.permutation(n_pool)
            idx24 = perm[:24000]
            iq = rng.choice(len(X_r3), size=6000, replace=False)
            Yq, Hq = Y_r5[iq], H_r5[iq]

            sd_y = np.maximum(np.std(Y11[idx24[2000:3000]][H11[idx24[2000:3000]]], axis=0), 1e-3)
            fam = C2FlatAdditiveSpline.create(Y11[idx24[:3000]][H11[idx24[:3000]]], sd_y=sd_y)
            cal = calibrate_crn(
                Y11[idx24[:2000]], H11[idx24[:2000]], Y1j[idx24[:2000]], H1j[idx24[:2000]], sd_y, B_QCD, cap=1.0
            )
            A11, A11d, A11d2 = absorbing_design_mats(fam, Y11[idx24], H11[idx24], True)
            A12, _, _ = absorbing_design_mats(fam, Y12[idx24], H12[idx24], False)
            A22, _, _ = absorbing_design_mats(fam, Y22[idx24[:12000]], H22[idx24[:12000]], False)
            Aqt, A1qt, _ = absorbing_design_mats(fam, Yq[:1500], Hq[:1500], True)
            Aqc, A1qc, _ = absorbing_design_mats(fam, Yq[1500:], Hq[1500:], True)

            g_k1 = fam.precompute_training_gram_k1(A11[:6000], [a[:6000] for a in A11d] if isinstance(A11d, list) else A11d[:6000], [a[:6000] for a in A11d2] if isinstance(A11d2, list) else A11d2[:6000])
            g_fu = fam.precompute_training_gram_k2(A11[:3000], A22[:3000], [a[:3000] for a in A11d] if isinstance(A11d, list) else A11d[:3000], [a[:3000] for a in A11d2] if isinstance(A11d2, list) else A11d2[:3000])
            g_p12 = fam.precompute_training_gram_k2(A11[:3000], A12[:3000], [a[:3000] for a in A11d] if isinstance(A11d, list) else A11d[:3000], [a[:3000] for a in A11d2] if isinstance(A11d2, list) else A11d2[:3000])
            g_p24 = fam.precompute_training_gram_k2(A11[:6000], A12[:6000], [a[:6000] for a in A11d] if isinstance(A11d, list) else A11d[:6000], [a[:6000] for a in A11d2] if isinstance(A11d2, list) else A11d2[:6000])

            X24 = X_nom[idx24]
            h24, _, _ = eval_obs(X24, obs)

            r5_blk.setdefault("calibration_by_obs", {}).setdefault(obs, []).append(cal)
            for md, eps2_u in (("plug", cal["eps2_plugin"]), ("bet1", cal["eps2"]), ("bet1_guard", cal["eps2"])):
                alpha_u = 0.04 if md != "plug" else 0.05
                flip_r = cal["exception_hi"] if md != "plug" else cal["flip_rate"]
                # k=1
                br1 = fam.fit_s1_bridge(h24[:6000], A11[:6000], Aqt, A1qt, g_k1, B=B_QCD, eps1=0.0, eps2=eps2_u, transport_mode="w2", m_cert=18000, nQ_cert=4500, alpha=alpha_u)
                eps_single = eps2_u
                if md=="bet1_guard":
                    br1,eps_single,zero=r5_guard(br1,h24[:6000],A11[:6000],None,eps2_u,flip_r,B_QCD)
                    rec[md]["k1_24k"]["zeros"]+=int(zero)
                gqt, gsqt = fam.eval_val_and_grad_sq(Aqt, A1qt, br1["w"])
                gqc, gsqc = fam.eval_val_and_grad_sq(Aqc, A1qc, br1["w"])
                gr1 = safe_g_range(br1["g_range"]); fp1 = (gr1[1] - gr1[0]) * flip_r
                c1 = certify_archival_s1_coupled("chi2_zeroslack", h24[6000:], A11[6000:] @ br1["w"], gqc, gsqc, h24[:6000], A11[:6000] @ br1["w"], gqt, gsqt, gr1, br1["L_g"], br1["beta_g"], B_QCD, 0.0, eps_single, transport_mode=br1["mode"], alphas=(alpha_u,), h_bounds=(0.0, 1.0))
                lo1, hi1 = max(0.0, c1[alpha_u]["lo"] - fp1) * sc, min(1.0, c1[alpha_u]["hi"] + fp1) * sc
                rec[md]["k1_24k"]["w"].append(hi1 - lo1)
                if lo1 <= th <= hi1:
                    rec[md]["k1_24k"]["cov"] += 1

                for m_nm, m_sz, A2_arr, gr_m in (("full_12k", 12000, A22, g_fu), ("pu_12k", 12000, A12, g_p12), ("pu_24k", 24000, A12, g_p24)):
                    ntr = m_sz // 4
                    br = fam.fit_paired_bridge(h24[:ntr], A11[:ntr], A2_arr[:ntr], Aqt, A1qt, gr_m, B=B_QCD, eps1=0.0, eps2=eps2_u, transport_mode="w2", m_cert=m_sz - ntr, nQ_cert=4500, alpha=alpha_u)
                    eps_pair = eps2_u
                    if md=="bet1_guard":
                        br,eps_pair,zero=r5_guard(br,h24[:ntr],A11[:ntr],A2_arr[:ntr],eps2_u,flip_r,B_QCD)
                        rec[md][m_nm]["zeros"]+=int(zero)
                    gqt, gsqt = fam.eval_val_and_grad_sq(Aqt, A1qt, br["w"])
                    gqc, gsqc = fam.eval_val_and_grad_sq(Aqc, A1qc, br["w"])
                    gr = safe_g_range(br["g_range"]); fp = (gr[1] - gr[0]) * flip_r
                    c2 = certify_unified_k2("chi2_zeroslack", X24[ntr:m_sz], h24[ntr:m_sz], A11[ntr:m_sz] @ br["w"], A2_arr[ntr:m_sz] @ br["w"], gqc, gsqc, X24[:ntr], h24[:ntr], A11[:ntr] @ br["w"], A2_arr[:ntr] @ br["w"], gqt, gsqt, gr, br["L_g"], br["beta_g"], B_QCD, 0.0, eps_pair, transport_mode=br["mode"], alphas=(alpha_u,), h_bounds=(0.0, 1.0))
                    lo, hi = max(0.0, c2[alpha_u]["lo"] - fp) * sc, min(1.0, c2[alpha_u]["hi"] + fp) * sc
                    rec[md][m_nm]["w"].append(hi - lo)
                    if lo <= th <= hi:
                        rec[md][m_nm]["cov"] += 1

        r5_blk[obs] = {}
        for md in modes:
            wk1 = float(np.mean(rec[md]["k1_24k"]["w"]))
            r5_blk[obs][md] = {
                m: {
                    "w_mean": float(np.mean(rec[md][m]["w"])),
                    "vs_k1_pct": float(100.0 * (np.mean(rec[md][m]["w"]) - wk1) / wk1),
                    "cov": int(rec[md][m]["cov"]),
                    "fallback_count": int(rec[md][m]["zeros"]),
                }
                for m in mnames
            }
    print(f"  [BLOCK 4B R5-JES] DONE {det} mu={mu}", flush=True)
    return f"{det}_mu{mu}", r5_blk


# Exact C++ isolated wall-time micro-benchmark (measured on INPAC: 10 Geant4 hard-scatter snapshots x 200 overlay+reco reps/mu)
# Cross-checked against all 320 Stage B production logs (64,000 Geant4 calls, non-G4 avg 116.03 ms/view across 18 reco views).
MEASURED_CB_TIMING = {
    "source": "INPAC isolated C++ micro-benchmark (g4_cms_sim_v2 functions: samplePileupOverlay + reconstructFromSnapshot for BOTH CaloJet-CS and PF-CHS-CS, 200 reps/mu) + 320 Stage B production logs (64,000 Geant4 calls)",
    "hard_scatter_g4_sec_stageB_mean": 6.8063,
    "hard_scatter_g4_sec_stageB_sd": 0.8783,
    "hard_scatter_g4_sec_microbench_mean": 6.933,
    "pythia8_gen_ms_per_event": 36.74,
    "stageB_320shards_non_g4_sec_per_event_18views": 2.0886,
    "stageB_320shards_non_g4_ms_per_view": 116.03,
    "by_mu": {
        "0":   {"cb_ms_mean": 3.10,   "cb_ms_sd": 1.22,  "c_ratio_pct": 0.046, "c_ratio": 0.00046, "per_event_cpu_saving_pct": 49.98, "equal_cpu_m_pu_det_only": 23989, "equal_cpu_m_pu_incl_py8": 23925},
        "40":  {"cb_ms_mean": 45.02,  "cb_ms_sd": 10.26, "c_ratio_pct": 0.661, "c_ratio": 0.00661, "per_event_cpu_saving_pct": 49.67, "equal_cpu_m_pu_det_only": 23843, "equal_cpu_m_pu_incl_py8": 23780},
        "140": {"cb_ms_mean": 144.58, "cb_ms_sd": 21.96, "c_ratio_pct": 2.124, "c_ratio": 0.02124, "per_event_cpu_saving_pct": 48.96, "equal_cpu_m_pu_det_only": 23511, "equal_cpu_m_pu_incl_py8": 23452},
        "200": {"cb_ms_mean": 216.76, "cb_ms_sd": 29.21, "c_ratio_pct": 3.185, "c_ratio": 0.03185, "per_event_cpu_saving_pct": 48.46, "equal_cpu_m_pu_det_only": 23281, "equal_cpu_m_pu_incl_py8": 23225},
    },
    "collaboration_sensitivity_scenarios": {
        "c_0.00": {"c_ratio": 0.00, "m_pu_eq_cpu": 24000, "per_event_saving_pct": 50.0},
        "c_0.10": {"c_ratio": 0.10, "m_pu_eq_cpu": 22000, "per_event_saving_pct": 45.5},
        "c_0.25": {"c_ratio": 0.25, "m_pu_eq_cpu": 20000, "per_event_saving_pct": 40.0},
        "c_0.50": {"c_ratio": 0.50, "m_pu_eq_cpu": 18000, "per_event_saving_pct": 33.3},
        "c_1.00": {"c_ratio": 1.00, "m_pu_eq_cpu": 16000, "per_event_saving_pct": 25.0},
    },
}


def cost_budget(mu):
    # Historical timing inputs, no assertion of a fresh wall-clock measurement.
    h = MEASURED_CB_TIMING["hard_scatter_g4_sec_stageB_mean"]
    c = MEASURED_CB_TIMING["by_mu"][str(mu)]["cb_ms_mean"]/1000
    g = MEASURED_CB_TIMING["pythia8_gen_ms_per_event"]/1000
    require(min(h,c,g)>0, "missing cost inputs")
    return tuple(int(12000*(2*h+2*c+gen)/(h+2*c+gen)) for gen in (0,g))


def _all_shard_specs():
    specs = []
    for det in ("pf", "calo"):
        for mu in (0, 40, 140, 200):
            specs.append(("b2", det, mu))
    for det in ("pf", "calo"):
        for mu in (40, 140, 200):
            for ts in range(0, 100, 10):
                specs.append(("b3", det, mu, ts, ts + 10))
    for det in ("pf", "calo"):
        for mu in (40, 140, 200):
            specs.append(("b4b", det, mu))
    return specs


def _load_globals():
    files = {"nom": "g4_py8_nom_32k.npz", "r1": "g4_py8_r1_10k.npz",
             "r3": "g4_hw7_pair_10k.npz", "zw": "g4_py8_zw_5k.npz"}
    _G.clear()
    for k, path in files.items():
        _G[k] = load_cache(MERGED_DIR/path, k in ("nom", "r3"))
    audit = audit_pools(_G)
    stamp = {f:cache_digest(MERGED_DIR/f) for f in files.values()}
    for f in (__file__, calibrate_crn.__code__.co_filename, certify_unified_k2.__code__.co_filename,
              eval_obs.__code__.co_filename, absorbing_design_mats.__code__.co_filename):
        stamp[Path(f).name] = cache_digest(f)
    n_total_fid = int(len(_G["nom"]["X"]))
    return {
        "n_raw_generated_hepmc": int(_G["nom"]["n_raw"]),
        "n_total_fiducial_rows": n_total_fid,
        "n_pilot_reserved": N_PILOT,
        "n_anova_train": 4000,
        "n_anova_eval": n_total_fid - N_PILOT - 4000,
        "n_blind_rows": n_total_fid - N_PILOT,
        "pilot_blind_row_overlap": int(np.intersect1d(np.arange(N_PILOT),
                                                       np.arange(N_PILOT, n_total_fid)).size),
        "shared_shower_across_events": None,
        "stamp": stamp, **audit,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="V10 Selective Detector Resimulation Audit")
    parser.add_argument("--shard", type=int, default=None, help="Run atomic HTCondor shard index 0..73")
    parser.add_argument("--merge", action="store_true", help="Merge all 74 shards + run Block 1 & 4A")
    parser.add_argument("--shard-dir", type=str, default=str(RUN_ROOT / "v10_guarded_shards"))
    args = parser.parse_args()

    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    specs = _all_shard_specs()

    if args.shard is not None:
        idx = args.shard
        if not (0 <= idx < len(specs)):
            raise ValueError(f'Shard {idx} out of range 0..{len(specs) - 1}')
        inventory = _load_globals()
        spec = specs[idx]
        kind = spec[0]
        if kind == "b2":
            res = _run_block2_combo((spec[1], spec[2]))
        elif kind == "b3":
            res = _run_block3_chunk((spec[1], spec[2], spec[3], spec[4]))
        elif kind == "b4b":
            key, val = _run_block4b_combo((spec[1], spec[2]))
            res = {"key": key, "val": val}
        else:
            raise ValueError(kind)
        shard_dir.mkdir(parents=True, exist_ok=True)
        out_p = shard_dir / f"shard_{idx:03d}.json"
        obj = {"idx": idx, "kind": kind, "spec": list(spec), "data": res, "stamp": inventory["stamp"]}
        validate_shard(obj, idx, spec, inventory["stamp"])
        write_json(out_p, obj)
        print(f"SHARD {idx:03d} ({spec}) COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)
        return

    inventory = _load_globals()
    print(f"INVENTORY VERIFIED: {inventory}", flush=True)

    if args.merge:
        missing = [i for i in range(len(specs)) if not (shard_dir / f"shard_{i:03d}.json").exists()]
        if not (not missing):
            raise ValueError(f'Missing {len(missing)} shards: {missing[:10]}')
        b2_list, b3_chunks, b4b_list = [], [], []
        for i in range(len(specs)):
            obj = json.loads((shard_dir / f"shard_{i:03d}.json").read_text(encoding="utf-8"))
            validate_shard(obj, i, specs[i], inventory["stamp"])
            if obj["kind"] == "b2":
                b2_list.append(obj["data"])
            elif obj["kind"] == "b3":
                b3_chunks.append(obj["data"])
            elif obj["kind"] == "b4b":
                b4b_list.append((obj["data"]["key"], obj["data"]["val"]))
        print(f"LOADED ALL {len(specs)} ATOMIC SHARDS cleanly.", flush=True)
    else:
        ctx = mp.get_context("fork")
        n_workers = min(24, os.cpu_count() or 8)
        b2_tasks = [(det, mu) for det in ("pf", "calo") for mu in (0, 40, 140, 200)]
        b3_tasks = [(det, mu, ts, ts + 20) for det in ("pf", "calo") for mu in (40, 140, 200) for ts in range(0, 100, 20)]
        b4b_tasks = [(det, mu) for det in ("pf", "calo") for mu in (40, 140, 200)]
        with ctx.Pool(processes=n_workers) as pool:
            b2_list = pool.map(_run_block2_combo, b2_tasks)
            b3_chunks = pool.map(_run_block3_chunk, b3_tasks)
            b4b_list = pool.map(_run_block4b_combo, b4b_tasks)

    b2 = {f"{r['det']}_mu{r['mu']}": r for r in b2_list}
    b3 = _merge_block3_chunks(b3_chunks)
    require(len(b2_list) == len(b2) == 8 and len(b3) == 6 and
            len(dict(b4b_list)) == len(b4b_list) == 6, "missing or duplicate experiment")
    b4 = {"mblib_pu_sensitivity": _run_block4a_mblib(), "r5_jes_pu_stress": dict(b4b_list)}
    b1 = run_block1_phase1_fourway()

    payload = {
        "meta": {
            "B_qcd": B_QCD,
            "B_r4_est": B_R4_EST,
            "n_trials_block2": 20,
            "n_trials_block3": 100,
            "elapsed_sec": float(time.time() - t0),
        },
        "hepmc_inventory_audit": inventory,
        "archived_cb_timing_inputs": MEASURED_CB_TIMING,
        "guarded_budgets_det_and_total": {str(mu): cost_budget(mu) for mu in [40,140,200]},
        "r5_method": "fixed-cap pointwise, alpha 0.01 calibration + 0.04 CI, plugin exploratory",
        "block1_phase1_fourway": b1,
        "block2_phase2_matched12k_and_pu0": b2,
        "block3_phase3_4_100tr_budget": b3,
        "block4_robustness": b4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT_JSON, payload)
    print(f"\nALL V10 BLOCKS COMPLETE IN {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
