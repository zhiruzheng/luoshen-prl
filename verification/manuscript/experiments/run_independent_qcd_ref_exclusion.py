# -*- coding: utf-8 -*-
"""Strictly Disjoint Independent-QCD-Reference Physical Exclusion Study (Zero Extra Geant4 Calls).

Addresses two methodological limitations of fixed-point generator reference tests:
  1. Strictly disjoint event pools: detector-simulation MC (`nom[2000:]`, 24,497 events),
     experimental target data Q, and the independent truth-level QCD reference sample R_ref
     share zero rows or truth descriptors on every split.
  2. Exact finite-sample propagation of reference uncertainty: combines all three mutually
     independent certification streams (detector MC S_i, experimental data G_j, and
     independent QCD reference H_k) inside a single coupled betting supermartingale for
     Delta = theta(P) - theta_ref at exact finite-sample level alpha = 0.05 (one-sided and
     two-sided), alongside a modular union-bound diagnostic and matched 3-stream split FLCI.

Evaluates:
  - Sharp null control (f_W = 0%, disjoint Pythia 8 Monash target vs disjoint Pythia 8 Monash ref)
    and cross-tune null control (vs separate-file Pythia 8 A14 ref);
  - 15% hadronic W alternative against three independent QCD references:
    disjoint Pythia 8 Monash (r1 split: 3,329 ref / 5,000 tgt), separate-file Pythia 8 A14
    (4,184 ref), and separate-file Herwig 7 (8,081 ref);
  - Five strategies on unified seeds across 100 splits (PF & Calo at <mu> in {40, 140, 200}):
    k1_24k, flci_24k, pu_12k (50% hard-scatter Geant4), pu_eqcpu, and full_12k;
  - Strictly zero-overlap 2-fold control (Fold A vs Fold B share zero MC, reference, or target rows).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _env in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ.setdefault(_env + "_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = Path(os.environ.get("LUOSHEN_G4_RUN_ROOT", str(REPO_ROOT / "data" / "geant4_fullsim")))
MERGED_DIR = RUN_ROOT / "merged_npz"
OUT_DIR_DEFAULT = REPO_ROOT / "results" / "independent_qcd_ref"

for _p in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    _quadratic_candidates,
    certify_archival_s1_coupled,
    certify_unified_k2,
)
from luoshen_checks import audit_pools, cache_digest, load_cache, require, write_json
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs
from run_inpac_v9_geant4_closure import absorbing_design_mats, safe_g_range
from run_inpac_v10_selective_pu import MEASURED_CB_TIMING, cost_budget

B_QCD = 0.376
N_PILOT = 2000
N_REF_PY8 = 3329
N_TGT = 5000
N_W_ALT = 750
N_QCD_ALT = N_TGT - N_W_ALT
OBS_LIST = ("mean_mSD", "mean_mass", "W_2D_smooth", "W_2D_mSD_smooth")
METHODS = ("k1_24k", "flci_24k", "pu_12k", "pu_eqcpu", "full_12k")
REGIMES = ("null_py8", "null_a14", "alt_py8", "alt_a14", "alt_hw7")
MODULAR_OBS = ("mean_mSD", "mean_mass")
MODULAR_REGS = ("null_py8", "alt_py8", "alt_a14")


def predictable_betting_ucb(x: np.ndarray, delta: float) -> float:
    """Exact non-asymptotic predictable-betting one-sided UCB for i.i.d. x in [0, 1].

    Uses predictable running variance (depending only on past indices) to set
    m-independent bets lam_i in [0, 0.95]. Because 1 + lam_i * (m - x_i) >= 0.05 > 0
    is strictly increasing in m for every x_i in [0, 1], E[prod_i (1 + lam_i*(mu - X_i))] = 1
    by the tower property, so bisection on sum log(1 + lam_i*(m - x_i)) >= log(1/delta)
    gives a deterministic exact upper confidence bound with P(mu > U) <= delta.
    """
    arr = np.asarray(x, dtype=float)
    require(
        0.0 < delta < 1.0 and arr.ndim == 1 and arr.size >= 2
        and np.isfinite(arr).all() and arr.min() >= -1e-12 and arr.max() <= 1.0 + 1e-12,
        "invalid bounded sample or delta for predictable_betting_ucb",
    )
    arr = np.clip(arr, 0.0, 1.0)
    n = arr.size
    csum = np.concatenate([[0.0], np.cumsum(arr[:-1])])
    mu_hat = (0.5 + csum) / (1.0 + np.arange(n, dtype=float))
    vsum = np.concatenate([[0.0], np.cumsum((arr[:-1] - mu_hat[:-1]) ** 2)])
    var_hat = (0.25 + vsum) / (1.0 + np.arange(n, dtype=float))
    lam = np.minimum(0.95, np.sqrt(2.0 * np.log(1.0 / delta) / (n * np.maximum(var_hat, 1e-8))))
    target = float(np.log(1.0 / delta))
    lo, hi = 0.0, 1.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if float(np.log1p(lam * (mid - arr)).sum()) >= target:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _tune_coupled_bet_3stream(
    S_tr: np.ndarray,
    c_S_raw: float,
    M_S: float,
    G_tr: np.ndarray,
    M_G: float,
    H_tr: np.ndarray,
    M_H: float,
    m: int,
    nQ: int,
    nR: int,
    delta: float,
    exact_ll: bool = False,
):
    """Freeze deterministic (D, c_S, c_G, c_H) strictly on training data."""
    c_S = min(float(c_S_raw), float(M_S) - 1e-6)
    c_G = min(float(np.mean(G_tr)), float(M_G) - 1e-6)
    c_H = min(float(np.mean(H_tr)), float(M_H) - 1e-6)
    dS = max(float(M_S - c_S), 1e-6)
    dG = max(float(M_G - c_G), 1e-6)
    dH = max(float(M_H - c_H), 1e-6)
    D_max = 0.85 * min(m / dS, nQ / dG, nR / dH)
    var_tot = (
        float(np.var(S_tr, ddof=1)) / m
        + float(np.var(G_tr, ddof=1)) / nQ
        + float(np.var(H_tr, ddof=1)) / nR
    )
    cost = float(np.log(1.0 / delta))
    D_opt = float(np.clip(np.sqrt(2.0 * cost / max(var_tot, 1e-12)), 1e-6, D_max))
    if not exact_ll:
        pe = c_S + c_G + c_H + cost / D_opt + 0.5 * var_tot * D_opt
        return D_opt, c_S, c_G, c_H, pe
    best_pe, best_D = np.inf, None
    for fac in (0.70, 0.88, 1.0, 1.15):
        D = float(np.clip(D_opt * fac, 1e-6, D_max))
        bS, bG, bH = D / m, D / nQ, D / nR
        if (
            1.0 + bS * (c_S - M_S) <= 1e-8
            or 1.0 + bG * (c_G - M_G) <= 1e-8
            or 1.0 + bH * (c_H - M_H) <= 1e-8
        ):
            continue
        fS = 1.0 + bS * (c_S - S_tr)
        fG = 1.0 + bG * (c_G - G_tr)
        fH = 1.0 + bH * (c_H - H_tr)
        if np.any(fS <= 1e-10) or np.any(fG <= 1e-10) or np.any(fH <= 1e-10):
            continue
        ll = (
            (m / len(S_tr)) * float(np.sum(np.log(fS)))
            + (nQ / len(G_tr)) * float(np.sum(np.log(fG)))
            + (nR / len(H_tr)) * float(np.sum(np.log(fH)))
        )
        pe = c_S + c_G + c_H + (cost - ll) / D
        if np.isfinite(pe) and pe < best_pe:
            best_pe, best_D = pe, D
    if best_D is None:
        return D_opt, c_S, c_G, c_H, c_S + c_G + c_H + cost / D_opt + 0.5 * var_tot * D_opt
    return best_D, c_S, c_G, c_H, best_pe


def certify_diff_3stream(
    mode: str,
    h_ce: np.ndarray,
    g1_ce: np.ndarray,
    g2_ce: np.ndarray | None,
    gq_ce: np.ndarray,
    href_ce: np.ndarray,
    h_tr: np.ndarray,
    g1_tr: np.ndarray,
    g2_tr: np.ndarray | None,
    gq_tr: np.ndarray,
    href_tr: np.ndarray,
    g_range: tuple[float, float],
    B: float,
    alphas: tuple[float, ...] = (0.05, 0.10),
    h_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict:
    """Exact finite-sample 3-stream coupled betting CI for Delta = theta(P) - theta_ref.

    For each alpha in alphas, sets delta = alpha / 2 in each sign s in {+1, -1}:
      - alpha = 0.05 gives a two-sided 95% CI [lo, hi] for Delta;
      - alpha = 0.10 gives lo satisfying P(Delta < lo) <= 0.05 (exact 95% one-sided LCB).

    Supports:
      - mode == "k1": single-draw conservative score S = R + a*(R - mu_tr)^2;
      - mode == "k2": paired or selective pileup-only cross score
        S = 0.5*(R1 + R2) + a*(R1 - mu_tr)*(R2 - mu_tr), valid for both full replication
        (E[R1 R2] = A) and selective pileup-only replication (E[R1 R2] = A + V_S >= A).
    """
    require(mode in ("k1", "k2"), f"invalid mode {mode}")
    require(B >= 0.0 and np.isfinite(B), "invalid B")
    h_lo, h_hi = float(h_bounds[0]), float(h_bounds[1])
    g_lo, g_hi = float(g_range[0]), float(g_range[1])
    require(h_lo < h_hi and g_lo <= g_hi, "invalid support bounds")
    m, nQ, nR = len(h_ce), len(gq_ce), len(href_ce)
    require(m >= 2 and nQ >= 2 and nR >= 2, "insufficient certification counts")
    if mode == "k2":
        require(g2_ce is not None and g2_tr is not None and len(g2_ce) == m and len(g2_tr) == len(h_tr),
                "paired mode requires matched second readout")
    else:
        require(g2_ce is None and g2_tr is None, "k1 mode must not receive second readout")

    require(
        np.all(np.isfinite(h_ce)) and np.all(np.isfinite(g1_ce))
        and np.all(np.isfinite(gq_ce)) and np.all(np.isfinite(href_ce)),
        "nonfinite certification input",
    )
    require(
        h_ce.min() >= h_lo - 1e-10 and h_ce.max() <= h_hi + 1e-10
        and href_ce.min() >= h_lo - 1e-10 and href_ce.max() <= h_hi + 1e-10
        and g1_ce.min() >= g_lo - 1e-9 and g1_ce.max() <= g_hi + 1e-9
        and gq_ce.min() >= g_lo - 1e-9 and gq_ce.max() <= g_hi + 1e-9,
        "certification observation outside declared support",
    )
    if mode == "k2":
        require(g2_ce.min() >= g_lo - 1e-9 and g2_ce.max() <= g_hi + 1e-9, "g2_ce outside support")

    out = {}
    for alpha in alphas:
        require(0.0 < alpha < 1.0, "invalid alpha")
        delta = alpha / 2.0
        endpoints = {}
        for sname, s in (("upper", 1.0), ("lower", -1.0)):
            G_tr, G_ce = s * gq_tr, s * gq_ce
            M_G = g_hi if s > 0 else -g_lo
            H_tr, H_ce = -s * href_tr, -s * href_ce
            M_H = -h_lo if s > 0 else h_hi
            R1_tr, R1_ce = s * (h_tr - g1_tr), s * (h_ce - g1_ce)
            R2_tr = R1_tr if mode == "k1" else s * (h_tr - g2_tr)
            R2_ce = R1_ce if mode == "k1" else s * (h_ce - g2_ce)
            R_min = (h_lo - g_hi) if s > 0 else (-h_hi + g_lo)
            R_max = (h_hi - g_lo) if s > 0 else (-h_lo + g_hi)
            mu_tr = float(np.clip(0.5 * np.mean(R1_tr + R2_tr), R_min, R_max))
            H_R = max(R_max - mu_tr, mu_tr - R_min)

            lin_tr = R1_tr if mode == "k1" else 0.5 * (R1_tr + R2_tr)
            quad_tr = ((R1_tr - mu_tr) ** 2) if mode == "k1" else ((R1_tr - mu_tr) * (R2_tr - mu_tr))
            screen = []
            for a in _quadratic_candidates(R1_tr, R2_tr, mu_tr, B, H_R, m, delta):
                S_tr = lin_tr + a * quad_tr
                M_S = R_max + a * (H_R ** 2)
                D, c_S, c_G, c_H, pe = _tune_coupled_bet_3stream(
                    S_tr, float(np.mean(S_tr)), M_S, G_tr, M_G, H_tr, M_H, m, nQ, nR, delta, exact_ll=False
                )
                screen.append(((B * B) / (4.0 * a) + pe, a, S_tr, M_S))
            screen.sort(key=lambda z: z[0])
            best_pred, best_cfg = np.inf, None
            for _, a, S_tr, M_S in screen[:3]:
                D, c_S, c_G, c_H, pe = _tune_coupled_bet_3stream(
                    S_tr, float(np.mean(S_tr)), M_S, G_tr, M_G, H_tr, M_H, m, nQ, nR, delta, exact_ll=True
                )
                pred = (B * B) / (4.0 * a) + pe
                if pred < best_pred:
                    best_pred, best_cfg = pred, (a, D, c_S, c_G, c_H, M_S)
            require(best_cfg is not None, "no finite 3-stream betting configuration")
            a, D, c_S, c_G, c_H, M_S = best_cfg
            S_ce = (
                R1_ce + a * ((R1_ce - mu_tr) ** 2)
                if mode == "k1"
                else 0.5 * (R1_ce + R2_ce) + a * (R1_ce - mu_tr) * (R2_ce - mu_tr)
            )
            require(
                np.all(S_ce <= M_S + 1e-9) and np.all(G_ce <= M_G + 1e-9) and np.all(H_ce <= M_H + 1e-9),
                "deterministic score cap exceeded",
            )
            bS, bG, bH = D / m, D / nQ, D / nR
            require(
                1.0 + bS * (c_S - M_S) > 0.0
                and 1.0 + bG * (c_G - M_G) > 0.0
                and 1.0 + bH * (c_H - M_H) > 0.0,
                "betting rate violates deterministic positivity bound",
            )
            fS = 1.0 + bS * (c_S - S_ce)
            fG = 1.0 + bG * (c_G - G_ce)
            fH = 1.0 + bH * (c_H - H_ce)
            require(
                np.all(fS > 0.0) and np.all(fG > 0.0) and np.all(fH > 0.0),
                "non-positive realized betting factor",
            )
            U_raw = (
                (B * B) / (4.0 * a)
                + c_S + c_G + c_H
                + (
                    np.log(1.0 / delta)
                    - float(np.sum(np.log(fS)))
                    - float(np.sum(np.log(fG)))
                    - float(np.sum(np.log(fH)))
                ) / D
            )
            require(np.isfinite(U_raw), "non-finite 3-stream bound")
            endpoints[sname] = float(U_raw)
        lo = max(h_lo - h_hi, -endpoints["lower"])
        hi = min(h_hi - h_lo, endpoints["upper"])
        empty = bool(lo > hi)
        if empty:
            lo, hi = h_lo - h_hi, h_hi - h_lo
        out[alpha] = {"lo": float(lo), "hi": float(hi), "width": float(hi - lo), "empty": int(empty)}
    return out


def compute_cost_ledger(mu: int) -> dict:
    """Explicit compute-cost ledger per strategy using Stage B measured C_S, C_B(mu), C_X."""
    c_s = MEASURED_CB_TIMING["hard_scatter_g4_sec_stageB_mean"]
    c_b = MEASURED_CB_TIMING["by_mu"][str(mu)]["cb_ms_mean"] / 1000.0
    c_x = MEASURED_CB_TIMING["pythia8_gen_ms_per_event"] / 1000.0
    m_eq_det, m_eq_tot = cost_budget(mu)
    full_det_sec = 12000.0 * (2.0 * c_s + 2.0 * c_b)
    specs = {
        "k1_24k":   (24000, 24000, 24000),
        "flci_24k": (24000, 24000, 24000),
        "pu_12k":   (12000, 12000, 24000),
        "pu_eqcpu": (m_eq_det, m_eq_det, 2 * m_eq_det),
        "full_12k": (12000, 24000, 24000),
    }
    ledger = {}
    for name, (n_ev, n_g4, n_ov) in specs.items():
        det_sec = n_g4 * c_s + n_ov * c_b
        tot_sec = det_sec + n_ev * c_x
        ledger[name] = {
            "unique_hepmc": int(n_ev),
            "g4_hard_scatter_calls": int(n_g4),
            "overlay_reco_calls": int(n_ov),
            "det_cpu_hours": float(det_sec / 3600.0),
            "det_cpu_rel_to_full": float(det_sec / full_det_sec),
            "tot_cpu_hours_incl_gen": float(tot_sec / 3600.0),
        }
    ledger["truth_ref_py8_3329"] = {
        "unique_hepmc": int(N_REF_PY8),
        "g4_hard_scatter_calls": 0,
        "overlay_reco_calls": 0,
        "gen_cpu_seconds": float(N_REF_PY8 * c_x),
        "rel_to_full_det_pct": float(100.0 * (N_REF_PY8 * c_x) / full_det_sec),
    }
    ledger["m_eq_det"] = int(m_eq_det)
    ledger["m_eq_tot"] = int(m_eq_tot)
    return ledger


def _run_chunk(task: tuple) -> dict:
    """Worker evaluating splits [t_start, t_end) for one (det, mu) combination."""
    det, mu, t_start, t_end, merged_dir_str = task
    merged_dir = Path(merged_dir_str)
    jc = "p" if det == "pf" else "c"
    nom = load_cache(merged_dir / "g4_py8_nom_32k.npz", True)
    r1 = load_cache(merged_dir / "g4_py8_r1_10k.npz", False)
    zw = load_cache(merged_dir / "g4_py8_zw_5k.npz", False)
    a14 = load_cache(merged_dir / "g4_py8_a14_5k.npz", False)
    hw7 = load_cache(merged_dir / "g4_hw7_pair_10k.npz", True)

    sl = slice(N_PILOT, None)
    X_nom = nom["X"][sl].astype(np.float64)
    Y11 = nom[f"{jc}{mu}_1"][sl].astype(np.float64);   H11 = nom[f"{jc}{mu}_1_has"][sl]
    Y12 = nom[f"{jc}{mu}_fhs"][sl].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"][sl]
    Y22 = nom[f"{jc}{mu}_ind"][sl].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"][sl]
    X_r1 = r1["X"].astype(np.float64); Y_r1 = r1[f"{jc}{mu}_1"].astype(np.float64); H_r1 = r1[f"{jc}{mu}_1_has"]
    X_zw = zw["X"].astype(np.float64); Y_zw = zw[f"{jc}{mu}_1"].astype(np.float64); H_zw = zw[f"{jc}{mu}_1_has"]
    X_a14 = a14["X"].astype(np.float64)
    X_hw7 = hw7["X"].astype(np.float64)
    del nom, r1, zw, a14, hw7
    m_eq, _ = cost_budget(mu)
    require(len(X_r1) == N_REF_PY8 + N_TGT, f"unexpected r1 length {len(X_r1)}")

    h_maps = {}
    truth_deltas = {}
    for obs in OBS_LIST:
        hn, sc, _ = eval_obs(X_nom, obs)
        hr, _, _ = eval_obs(X_r1, obs)
        ha, _, _ = eval_obs(X_a14, obs)
        hh, _, _ = eval_obs(X_hw7, obs)
        hw, _, _ = eval_obs(X_zw, obs)
        h_maps[obs] = (hn, hr, ha, hh, hw, float(sc))
        th_r1 = float(hr.mean() * sc)
        th_a14 = float(ha.mean() * sc)
        th_hw7 = float(hh.mean() * sc)
        th_alt = float((0.85 * hr.mean() + 0.15 * hw.mean()) * sc)
        truth_deltas[obs] = {
            "null_py8": 0.0,
            "null_a14": th_r1 - th_a14,
            "alt_py8": th_alt - th_r1,
            "alt_a14": th_alt - th_a14,
            "alt_hw7": th_alt - th_hw7,
        }

    rows = []
    modular_rows = []
    n_trq, n_ceq = N_TGT // 4, N_TGT - (N_TGT // 4)

    for t in range(t_start, t_end):
        rng = np.random.default_rng(660000 + 1000 * mu + (0 if det == "pf" else 500) + 211 * t)
        perm = rng.permutation(len(X_nom))
        idx24 = perm[:24000]
        require(len(np.unique(idx24)) == 24000, "duplicate MC index")

        # Strict zero-overlap partition of r1 into independent QCD reference vs target QCD
        pr1 = rng.permutation(len(X_r1))
        idx_ref_py8 = pr1[:N_REF_PY8]
        idx_tgt_qcd = pr1[N_REF_PY8:]
        require(
            len(idx_ref_py8) == N_REF_PY8 and len(idx_tgt_qcd) == N_TGT
            and len(np.intersect1d(idx_ref_py8, idx_tgt_qcd)) == 0,
            "reference/target overlap in r1",
        )
        # Independent 15% W mixture counts drawn separately for training and certification folds
        # (removes fixed-count hypergeometric coupling between train and cert splits).
        n_w_tr = int(rng.binomial(n_trq, 0.15))
        n_w_ce = int(rng.binomial(n_ceq, 0.15))
        n_q_tr = n_trq - n_w_tr
        n_q_ce = n_ceq - n_w_ce
        require(
            n_w_tr + n_w_ce <= len(X_zw) and n_q_tr + n_q_ce <= len(idx_tgt_qcd),
            "insufficient pool rows for independent Binomial mixture",
        )
        pw = rng.permutation(len(X_zw))
        iq_w_tr, iq_w_ce = pw[:n_w_tr], pw[n_w_tr : n_w_tr + n_w_ce]
        iq_q_tr, iq_q_ce = idx_tgt_qcd[:n_q_tr], idx_tgt_qcd[n_q_tr : n_q_tr + n_q_ce]
        require(
            np.intersect1d(iq_w_tr, iq_w_ce).size == 0
            and np.intersect1d(iq_q_tr, iq_q_ce).size == 0
            and np.intersect1d(idx_ref_py8, np.concatenate([iq_q_tr, iq_q_ce])).size == 0,
            "train/cert/ref overlap in independent mixture",
        )
        p_tr = rng.permutation(n_trq)
        p_ce = rng.permutation(n_ceq)
        Y_null, H_null = Y_r1[idx_tgt_qcd], H_r1[idx_tgt_qcd]
        Y_alt_tr = np.vstack([Y_r1[iq_q_tr], Y_zw[iq_w_tr]])[p_tr]
        H_alt_tr = np.concatenate([H_r1[iq_q_tr], H_zw[iq_w_tr]])[p_tr]
        Y_alt_ce = np.vstack([Y_r1[iq_q_ce], Y_zw[iq_w_ce]])[p_ce]
        H_alt_ce = np.concatenate([H_r1[iq_q_ce], H_zw[iq_w_ce]])[p_ce]

        tr12 = idx24[:3000]
        sd_y = np.maximum(np.std(Y11[tr12][H11[tr12]], axis=0), 1e-3)
        fam = C2FlatAdditiveSpline.create(Y11[tr12][H11[tr12]], sd_y=sd_y)
        # Derivatives are only needed on the <=6,000 training rows; avoids 4x redundant RAM!
        A11_tr6, A11d, A11d2 = absorbing_design_mats(fam, Y11[idx24[:6000]], H11[idx24[:6000]], True)
        A11_ce18, _, _ = absorbing_design_mats(fam, Y11[idx24[6000:]], H11[idx24[6000:]], False)
        A11 = np.vstack([A11_tr6, A11_ce18])
        del A11_tr6, A11_ce18
        A12, _, _ = absorbing_design_mats(fam, Y12[idx24], H12[idx24], False)
        A22, _, _ = absorbing_design_mats(fam, Y22[idx24[:12000]], H22[idx24[:12000]], False)

        def slA(msz):
            ntr = msz // 4
            return (
                A11[:ntr], [a[:ntr] for a in A11d], [a[:ntr] for a in A11d2],
                A11[ntr:msz], A12[:ntr], A12[ntr:msz],
            )

        a1t_24, d1_24, d2_24, a1c_24, _, _ = slA(24000)
        g_k1 = fam.precompute_training_gram_k1(a1t_24, d1_24, d2_24)
        a1t_12, d1_12, d2_12, a1c_12, a2t_12, a2c_12 = slA(12000)
        g_pu12 = fam.precompute_training_gram_k2(a1t_12, a2t_12, d1_12, d2_12)
        g_fu12 = fam.precompute_training_gram_k2(a1t_12, A22[:3000], d1_12, d2_12)
        a1t_eq, d1_eq, d2_eq, a1c_eq, a2t_eq, a2c_eq = slA(m_eq)
        g_pueq = fam.precompute_training_gram_k2(a1t_eq, a2t_eq, d1_eq, d2_eq)

        Aq_null = (
            absorbing_design_mats(fam, Y_null[:n_trq], H_null[:n_trq], True)[:2]
            + absorbing_design_mats(fam, Y_null[n_trq:], H_null[n_trq:], True)[:2]
        )
        Aq_alt = (
            absorbing_design_mats(fam, Y_alt_tr, H_alt_tr, True)[:2]
            + absorbing_design_mats(fam, Y_alt_ce, H_alt_ce, True)[:2]
        )
        X24 = X_nom[idx24]

        for obs in OBS_LIST:
            hn, hr, ha, hh, _, sc = h_maps[obs]
            h24 = hn[idx24]
            td_map = truth_deltas[obs]

            bridges = {}
            for tkey, (A0_qt, A1_qt, A0_qc, A1_qc) in (("null", Aq_null), ("alt", Aq_alt)):
                br1 = fam.fit_s1_bridge(
                    h24[:6000], a1t_24, A0_qt, A1_qt, g_k1, B=B_QCD, eps1=0.0, eps2=0.0,
                    transport_mode="zero", m_cert=18000, nQ_cert=n_ceq, alpha=0.05,
                )
                br_pu12 = fam.fit_paired_bridge(
                    h24[:3000], a1t_12, a2t_12, A0_qt, A1_qt, g_pu12, B=B_QCD, eps1=0.0, eps2=0.0,
                    transport_mode="zero", m_cert=9000, nQ_cert=n_ceq, alpha=0.05,
                )
                br_pueq = fam.fit_paired_bridge(
                    h24[:m_eq // 4], a1t_eq, a2t_eq, A0_qt, A1_qt, g_pueq, B=B_QCD, eps1=0.0, eps2=0.0,
                    transport_mode="zero", m_cert=m_eq - m_eq // 4, nQ_cert=n_ceq, alpha=0.05,
                )
                br_fu12 = fam.fit_paired_bridge(
                    h24[:3000], a1t_12, A22[:3000], A0_qt, A1_qt, g_fu12, B=B_QCD, eps1=0.0, eps2=0.0,
                    transport_mode="zero", m_cert=9000, nQ_cert=n_ceq, alpha=0.05,
                )
                bridges[tkey] = (br1, br_pu12, br_pueq, br_fu12, A0_qt, A1_qt, A0_qc, A1_qc)

            # Modular union-bound cache per target (L_obs at alpha_cert=0.045 -> alphas=(0.09,))
            mod_lobs = {}
            if obs in MODULAR_OBS:
                for tkey in ("null", "alt"):
                    br1, br_pu12, br_pueq, br_fu12, A0_qt, A1_qt, A0_qc, A1_qc = bridges[tkey]
                    gqt1, gsqt1 = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
                    gqc1, gsqc1 = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
                    c1_m = certify_archival_s1_coupled(
                        "chi2_zeroslack", h24[6000:24000], a1c_24 @ br1["w"], gqc1, gsqc1,
                        h24[:6000], a1t_24 @ br1["w"], gqt1, gsqt1,
                        safe_g_range(br1["g_range"]), 0.0, 0.0, B_QCD, 0.0, 0.0,
                        transport_mode="zero", alphas=(0.09,), h_bounds=(0.0, 1.0),
                    )
                    m_lobs = {"k1_24k": max(0.0, c1_m[0.09]["lo"]) * sc}
                    for mnm, br, msz, a1t, a2t, a1c, a2c in (
                        ("pu_12k", br_pu12, 12000, a1t_12, a2t_12, a1c_12, a2c_12),
                        ("pu_eqcpu", br_pueq, m_eq, a1t_eq, a2t_eq, a1c_eq, a2c_eq),
                        ("full_12k", br_fu12, 12000, a1t_12, A22[:3000], a1c_12, A22[3000:12000]),
                    ):
                        ntr = msz // 4
                        gqt, gsqt = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br["w"])
                        gqc, gsqc = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br["w"])
                        c2_m = certify_unified_k2(
                            "chi2_zeroslack", X24[ntr:msz], h24[ntr:msz], a1c @ br["w"], a2c @ br["w"], gqc, gsqc,
                            X24[:ntr], h24[:ntr], a1t @ br["w"], a2t @ br["w"], gqt, gsqt,
                            safe_g_range(br["g_range"]), 0.0, 0.0, B_QCD, 0.0, 0.0,
                            transport_mode="zero", alphas=(0.09,), h_bounds=(0.0, 1.0),
                        )
                        m_lobs[mnm] = max(0.0, c2_m[0.09]["lo"]) * sc
                    mod_lobs[tkey] = m_lobs

            for reg, tkey, href_ce in (
                ("null_py8", "null", hr[idx_ref_py8]),
                ("null_a14", "null", ha),
                ("alt_py8",  "alt",  hr[idx_ref_py8]),
                ("alt_a14",  "alt",  ha),
                ("alt_hw7",  "alt",  hh),
            ):
                br1, br_pu12, br_pueq, br_fu12, A0_qt, A1_qt, A0_qc, A1_qc = bridges[tkey]
                g1t, g1c = a1t_24 @ br1["w"], a1c_24 @ br1["w"]
                gqt, gqc = A0_qt @ br1["w"], A0_qc @ br1["w"]
                c1 = certify_diff_3stream(
                    "k1", h24[6000:24000], g1c, None, gqc, href_ce,
                    h24[:6000], g1t, None, gqt, h24[:6000], safe_g_range(br1["g_range"]), B_QCD,
                )
                r_fl = h24[6000:24000] - g1c
                mu_fl = float(np.mean(r_fl) + np.mean(gqc) - np.mean(href_ce))
                se_fl = float(np.sqrt(
                    np.var(r_fl, ddof=1) / len(r_fl)
                    + np.var(gqc, ddof=1) / len(gqc)
                    + np.var(href_ce, ddof=1) / len(href_ce)
                ))
                b_fl = B_QCD * float(np.std(r_fl, ddof=1))
                hw_fl = float(ak_cv(b_fl / max(se_fl, 1e-12), 0.05) * se_fl)

                def eval_k2(br, msz, a1t, a2t, a1c, a2c):
                    ntr = msz // 4
                    c = certify_diff_3stream(
                        "k2", h24[ntr:msz], a1c @ br["w"], a2c @ br["w"], A0_qc @ br["w"], href_ce,
                        h24[:ntr], a1t @ br["w"], a2t @ br["w"], A0_qt @ br["w"], h24[:ntr],
                        safe_g_range(br["g_range"]), B_QCD,
                    )
                    return c[0.05]["lo"] * sc, c[0.05]["hi"] * sc, c[0.10]["lo"] * sc, int(c[0.05]["empty"] or c[0.10]["empty"])

                out_t = {
                    "k1_24k": (c1[0.05]["lo"] * sc, c1[0.05]["hi"] * sc, c1[0.10]["lo"] * sc, int(c1[0.05]["empty"] or c1[0.10]["empty"])),
                    "flci_24k": ((mu_fl - hw_fl) * sc, (mu_fl + hw_fl) * sc, (mu_fl - b_fl - 1.6448536 * se_fl) * sc, 0),
                    "pu_12k": eval_k2(br_pu12, 12000, a1t_12, a2t_12, a1c_12, a2c_12),
                    "pu_eqcpu": eval_k2(br_pueq, m_eq, a1t_eq, a2t_eq, a1c_eq, a2c_eq),
                    "full_12k": eval_k2(br_fu12, 12000, a1t_12, A22[:3000], a1c_12, A22[3000:12000]),
                }
                td = td_map[reg]
                ref_hat = float(href_ce.mean() * sc)
                for mname, (lo2, hi2, lo1, emp) in out_t.items():
                    rows.append({
                        "det": det, "mu": int(mu), "obs": obs, "reg": reg, "trial": int(t), "method": mname,
                        "margin_1s": float(lo1), "lo_2s": float(lo2), "hi_2s": float(hi2),
                        "width_2s": float(hi2 - lo2), "ref_hat": ref_hat, "true_delta": float(td),
                        "excl_1s": int(lo1 > 0.0), "excl_2s": int(lo2 > 0.0 or hi2 < 0.0),
                        "cov_2s": int(lo2 <= td <= hi2), "empty": int(emp),
                    })

                if obs in MODULAR_OBS and reg in MODULAR_REGS:
                    u_ref = predictable_betting_ucb(href_ce, 0.005) * sc
                    for mnm, l_obs in mod_lobs[tkey].items():
                        m_mod = float(l_obs - u_ref)
                        modular_rows.append({
                            "det": det, "mu": int(mu), "obs": obs, "reg": reg, "trial": int(t), "method": mnm,
                            "l_obs_045": float(l_obs), "u_ref_005": float(u_ref),
                            "margin_mod_1s": m_mod, "excl_mod_1s": int(m_mod > 0.0),
                        })

    return {"det": det, "mu": int(mu), "t_start": int(t_start), "t_end": int(t_end),
            "rows": rows, "modular_rows": modular_rows, "truth_deltas": truth_deltas}


def run_zero_overlap_twofold(merged_dir: Path) -> dict:
    """Strictly non-overlapping 2-fold control: Fold A and Fold B share ZERO MC, reference, or target rows."""
    nom = load_cache(merged_dir / "g4_py8_nom_32k.npz", True)
    r1 = load_cache(merged_dir / "g4_py8_r1_10k.npz", False)
    zw = load_cache(merged_dir / "g4_py8_zw_5k.npz", False)

    sl = slice(N_PILOT, None)
    X_nom = nom["X"][sl].astype(np.float64)
    X_r1 = r1["X"].astype(np.float64)
    X_zw = zw["X"].astype(np.float64)

    # Disjoint index partitions between Fold A and Fold B
    mc_folds = (np.arange(0, 12000), np.arange(12000, 24000))
    ref_folds = (np.arange(0, 1664), np.arange(4164, 5828))
    tgt_folds = (np.arange(1664, 4164), np.arange(5828, 8328))
    w_folds = (np.arange(0, 2000), np.arange(2000, 4000))
    require(np.intersect1d(mc_folds[0], mc_folds[1]).size == 0, "MC fold overlap")
    require(np.intersect1d(ref_folds[0], ref_folds[1]).size == 0, "ref fold overlap")
    require(np.intersect1d(tgt_folds[0], tgt_folds[1]).size == 0, "tgt fold overlap")
    require(np.intersect1d(w_folds[0], w_folds[1]).size == 0, "W fold overlap")
    for f in (0, 1):
        require(np.intersect1d(ref_folds[f], tgt_folds[f]).size == 0, "within-fold ref/tgt overlap")

    out = {}
    for det, jc in (("pf", "p"), ("calo", "c")):
        for mu in (40, 140, 200):
            Y11 = nom[f"{jc}{mu}_1"][sl].astype(np.float64);   H11 = nom[f"{jc}{mu}_1_has"][sl]
            Y12 = nom[f"{jc}{mu}_fhs"][sl].astype(np.float64); H12 = nom[f"{jc}{mu}_fhs_has"][sl]
            Y22 = nom[f"{jc}{mu}_ind"][sl].astype(np.float64); H22 = nom[f"{jc}{mu}_ind_has"][sl]
            Y_r1 = r1[f"{jc}{mu}_1"].astype(np.float64); H_r1 = r1[f"{jc}{mu}_1_has"]
            Y_zw = zw[f"{jc}{mu}_1"].astype(np.float64); H_zw = zw[f"{jc}{mu}_1_has"]

            cell = {}
            for obs in ("mean_mSD", "mean_mass"):
                hn, sc, _ = eval_obs(X_nom, obs)
                hr, _, _ = eval_obs(X_r1, obs)
                folds_out = []
                for f in (0, 1):
                    idx_m = mc_folds[f]
                    idx_r = ref_folds[f]
                    idx_q = tgt_folds[f]
                    idx_w = w_folds[f]
                    # 12k Single vs 12k PU-only vs 6k Full (equal 12k Geant4 call budget on 12k fold!)
                    rng_f = np.random.default_rng(88000 + mu * 10 + f)
                    ntq, nceq_f = 625, 1875
                    nw_tr = int(rng_f.binomial(ntq, 0.15))
                    nw_ce = int(rng_f.binomial(nceq_f, 0.15))
                    nq_tr, nq_ce = ntq - nw_tr, nceq_f - nw_ce
                    require(nw_tr + nw_ce <= len(idx_w) and nq_tr + nq_ce <= len(idx_q), "2-fold pool exhausted")
                    p_tr_f = rng_f.permutation(ntq)
                    p_ce_f = rng_f.permutation(nceq_f)
                    Y_null_tr, H_null_tr = Y_r1[idx_q[:ntq]], H_r1[idx_q[:ntq]]
                    Y_null_ce, H_null_ce = Y_r1[idx_q[ntq:]], H_r1[idx_q[ntq:]]
                    Y_alt_tr = np.vstack([Y_r1[idx_q[:nq_tr]], Y_zw[idx_w[:nw_tr]]])[p_tr_f]
                    H_alt_tr = np.concatenate([H_r1[idx_q[:nq_tr]], H_zw[idx_w[:nw_tr]]])[p_tr_f]
                    Y_alt_ce = np.vstack([Y_r1[idx_q[nq_tr : nq_tr + nq_ce]], Y_zw[idx_w[nw_tr : nw_tr + nw_ce]]])[p_ce_f]
                    H_alt_ce = np.concatenate([H_r1[idx_q[nq_tr : nq_tr + nq_ce]], H_zw[idx_w[nw_tr : nw_tr + nw_ce]]])[p_ce_f]

                    sd_y = np.maximum(np.std(Y11[idx_m[:1500]][H11[idx_m[:1500]]], axis=0), 1e-3)
                    fam = C2FlatAdditiveSpline.create(Y11[idx_m[:1500]][H11[idx_m[:1500]]], sd_y=sd_y)
                    A11, A11d, A11d2 = absorbing_design_mats(fam, Y11[idx_m], H11[idx_m], True)
                    A12, _, _ = absorbing_design_mats(fam, Y12[idx_m], H12[idx_m], False)
                    A22, _, _ = absorbing_design_mats(fam, Y22[idx_m[:6000]], H22[idx_m[:6000]], False)
                    g_k1 = fam.precompute_training_gram_k1(A11[:3000], [a[:3000] for a in A11d], [a[:3000] for a in A11d2])
                    g_pu = fam.precompute_training_gram_k2(A11[:3000], A12[:3000], [a[:3000] for a in A11d], [a[:3000] for a in A11d2])
                    g_fu = fam.precompute_training_gram_k2(A11[:1500], A22[:1500], [a[:1500] for a in A11d], [a[:1500] for a in A11d2])
                    hf = hn[idx_m]
                    href = hr[idx_r]
                    f_rec = {"fold": f}
                    for rname, (Yq_tr, Hq_tr, Yq_ce, Hq_ce) in (
                        ("null_py8", (Y_null_tr, H_null_tr, Y_null_ce, H_null_ce)),
                        ("alt_py8", (Y_alt_tr, H_alt_tr, Y_alt_ce, H_alt_ce)),
                    ):
                        A0_qt, A1_qt, _ = absorbing_design_mats(fam, Yq_tr, Hq_tr, True)
                        A0_qc, _, _ = absorbing_design_mats(fam, Yq_ce, Hq_ce, False)
                        br1 = fam.fit_s1_bridge(hf[:3000], A11[:3000], A0_qt, A1_qt, g_k1, B=B_QCD, eps1=0.0, eps2=0.0,
                                                transport_mode="zero", m_cert=9000, nQ_cert=1875, alpha=0.05)
                        brp = fam.fit_paired_bridge(hf[:3000], A11[:3000], A12[:3000], A0_qt, A1_qt, g_pu, B=B_QCD, eps1=0.0, eps2=0.0,
                                                    transport_mode="zero", m_cert=9000, nQ_cert=1875, alpha=0.05)
                        brf = fam.fit_paired_bridge(hf[:1500], A11[:1500], A22[:1500], A0_qt, A1_qt, g_fu, B=B_QCD, eps1=0.0, eps2=0.0,
                                                    transport_mode="zero", m_cert=4500, nQ_cert=1875, alpha=0.05)
                        c1 = certify_diff_3stream("k1", hf[3000:], A11[3000:] @ br1["w"], None, A0_qc @ br1["w"], href,
                                                  hf[:3000], A11[:3000] @ br1["w"], None, A0_qt @ br1["w"], hf[:3000],
                                                  safe_g_range(br1["g_range"]), B_QCD)
                        cp = certify_diff_3stream("k2", hf[3000:], A11[3000:] @ brp["w"], A12[3000:] @ brp["w"], A0_qc @ brp["w"], href,
                                                  hf[:3000], A11[:3000] @ brp["w"], A12[:3000] @ brp["w"], A0_qt @ brp["w"], hf[:3000],
                                                  safe_g_range(brp["g_range"]), B_QCD)
                        cf = certify_diff_3stream("k2", hf[1500:6000], A11[1500:6000] @ brf["w"], A22[1500:6000] @ brf["w"], A0_qc @ brf["w"], href,
                                                  hf[:1500], A11[:1500] @ brf["w"], A22[:1500] @ brf["w"], A0_qt @ brf["w"], hf[:1500],
                                                  safe_g_range(brf["g_range"]), B_QCD)
                        f_rec[rname] = {
                            "k1_12k_margin_1s": float(c1[0.10]["lo"] * sc),
                            "pu_12k_margin_1s": float(cp[0.10]["lo"] * sc),
                            "full_6k_margin_1s": float(cf[0.10]["lo"] * sc),
                            "k1_12k_width_2s": float(c1[0.05]["width"] * sc),
                            "pu_12k_width_2s": float(cp[0.05]["width"] * sc),
                            "full_6k_width_2s": float(cf[0.05]["width"] * sc),
                            "k1_12k_excl_1s": int(c1[0.10]["lo"] > 0.0),
                            "pu_12k_excl_1s": int(cp[0.10]["lo"] > 0.0),
                            "full_6k_excl_1s": int(cf[0.10]["lo"] > 0.0),
                        }
                    folds_out.append(f_rec)
                cell[obs] = folds_out
            out[f"{det}_mu{mu}"] = cell
    return out


def _paired_diff_summary(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    n = len(diff)
    mu = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(n, 1))
    return {
        "mean": mu,
        "sd": sd,
        "ci95": [float(mu - 1.96 * se), float(mu + 1.96 * se)],
        "q10_q50_q90": [float(np.quantile(diff, q)) for q in (0.10, 0.50, 0.90)],
        "wins_a_gt_b": int(np.sum(a > b)),
        "n": int(n),
    }


def summarize_results(all_rows: list[dict], all_mod: list[dict], n_trials: int) -> dict:
    """Aggregate trial rows into structured summary with margin quantiles, paired diffs, and exclusions."""
    by_combo = {}
    for det in ("pf", "calo"):
        for mu in (40, 140, 200):
            key = f"{det}_mu{mu}"
            sub_c = [r for r in all_rows if r["det"] == det and r["mu"] == mu]
            c_blk = {"cost_ledger": compute_cost_ledger(mu), "by_obs": {}}
            for obs in OBS_LIST:
                o_blk = {}
                for reg in REGIMES:
                    r_blk = {}
                    by_m = {}
                    for m in METHODS:
                        ms = sorted(
                            [r for r in sub_c if r["obs"] == obs and r["reg"] == reg and r["method"] == m],
                            key=lambda z: z["trial"],
                        )
                        require(len(ms) == n_trials, f"missing trials for {key} {obs} {reg} {m}")
                        by_m[m] = ms
                    m1_k1 = np.array([z["margin_1s"] for z in by_m["k1_24k"]])
                    m1_fl = np.array([z["margin_1s"] for z in by_m["flci_24k"]])
                    m1_fu = np.array([z["margin_1s"] for z in by_m["full_12k"]])
                    e1_fu = np.array([z["excl_1s"] for z in by_m["full_12k"]])
                    for m in METHODS:
                        ms = by_m[m]
                        m1 = np.array([z["margin_1s"] for z in ms])
                        w2 = np.array([z["width_2s"] for z in ms])
                        e1 = np.array([z["excl_1s"] for z in ms])
                        e2 = np.array([z["excl_2s"] for z in ms])
                        cov = int(sum(z["cov_2s"] for z in ms))
                        emp = int(sum(z["empty"] for z in ms))
                        r_blk[m] = {
                            "n_trials": int(n_trials),
                            "true_delta": float(ms[0]["true_delta"]),
                            "mean_margin_1s": float(m1.mean()),
                            "sd_margin_1s": float(m1.std(ddof=1)) if n_trials > 1 else 0.0,
                            "q10_q25_q50_q75_q90_margin_1s": [float(np.quantile(m1, q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90)],
                            "mean_width_2s": float(w2.mean()),
                            "sd_width_2s": float(w2.std(ddof=1)) if n_trials > 1 else 0.0,
                            "excl_1s": int(e1.sum()),
                            "excl_2s": int(e2.sum()),
                            "cov_2s": cov,
                            "n_empty": emp,
                            "paired_margin_minus_k1": _paired_diff_summary(m1, m1_k1),
                            "paired_margin_minus_flci": _paired_diff_summary(m1, m1_fl),
                            "paired_margin_minus_full": _paired_diff_summary(m1, m1_fu),
                            "only_full_1s": int(np.sum((e1_fu == 1) & (e1 == 0))),
                            "only_method_1s": int(np.sum((e1 == 1) & (e1_fu == 0))),
                        }
                    # Add modular union-bound summary when present
                    if obs in MODULAR_OBS and reg in MODULAR_REGS:
                        mod_blk = {}
                        for m in ("k1_24k", "pu_12k", "pu_eqcpu", "full_12k"):
                            mm = sorted(
                                [z for z in all_mod if z["det"] == det and z["mu"] == mu
                                 and z["obs"] == obs and z["reg"] == reg and z["method"] == m],
                                key=lambda z: z["trial"],
                            )
                            require(len(mm) == n_trials, f"missing modular rows {key} {obs} {reg} {m}")
                            m_arr = np.array([z["margin_mod_1s"] for z in mm])
                            m_3s = np.array([z["margin_1s"] for z in by_m[m]])
                            mod_blk[m] = {
                                "mean_margin_mod_1s": float(m_arr.mean()),
                                "excl_mod_1s": int(sum(z["excl_mod_1s"] for z in mm)),
                                "mean_u_ref_005": float(np.mean([z["u_ref_005"] for z in mm])),
                                "gain_3stream_over_modular": float(np.mean(m_3s - m_arr)),
                            }
                        r_blk["modular_union_bound"] = mod_blk
                    o_blk[reg] = r_blk
                c_blk["by_obs"][obs] = o_blk
            by_combo[key] = c_blk

    # Global null & coverage ledger (strictly separating matched-generator null from cross-tune A14 check
    # and finite-sample three-stream betting from asymptotic split FLCI).
    matched_null_rows = [r for r in all_rows if r["reg"] == "null_py8"]
    matched_null_bet = [r for r in matched_null_rows if r["method"] != "flci_24k"]
    matched_null_flci = [r for r in matched_null_rows if r["method"] == "flci_24k"]
    cross_tune_rows = [r for r in all_rows if r["reg"] == "null_a14"]
    alt_rows = [r for r in all_rows if r["reg"] in ("alt_py8", "alt_a14", "alt_hw7")]
    ledger = {
        "total_interval_checks": len(all_rows),
        "total_empty_intervals": int(sum(r["empty"] for r in all_rows)),
        "matched_null_bet_checks": len(matched_null_bet),
        "matched_null_bet_false_excl_1s": int(sum(r["excl_1s"] for r in matched_null_bet)),
        "matched_null_bet_false_excl_2s": int(sum(r["excl_2s"] for r in matched_null_bet)),
        "matched_null_flci_checks": len(matched_null_flci),
        "matched_null_flci_false_excl_1s": int(sum(r["excl_1s"] for r in matched_null_flci)),
        "matched_null_flci_false_excl_2s": int(sum(r["excl_2s"] for r in matched_null_flci)),
        "cross_tune_a14_checks": len(cross_tune_rows),
        "cross_tune_a14_rej_1s": int(sum(r["excl_1s"] for r in cross_tune_rows)),
        "cross_tune_a14_rej_2s": int(sum(r["excl_2s"] for r in cross_tune_rows)),
        "matched_null_cov_2s": int(sum(r["cov_2s"] for r in matched_null_rows)),
        "cross_tune_cov_2s": int(sum(r["cov_2s"] for r in cross_tune_rows)),
        "alt_cov_2s": int(sum(r["cov_2s"] for r in alt_rows)),
        "alt_total_checks": len(alt_rows),
    }
    return {"global_ledger": ledger, "by_combo": by_combo}


def run_synthetic_3stream_check(n_rep: int = 10000, seed: int = 20261219) -> dict:
    """Independent Monte Carlo check of finite-sample Type-I error and coverage for 3-stream betting.

    Tests BOTH:
      (1) Sharp null under P = P_0 = P_ref (B = 0.376, Delta = 0);
      (2) Adversarial boundary distribution P in P_B with exact D_chi2(P || P_0) = B^2,
          saturated residual alignment, and theta(P) = theta_ref (Delta = 0 on the boundary!).
    """
    rng = np.random.default_rng(seed)
    B = B_QCD
    # Discrete truth X in {0, 1} with P_0(X=1) = 0.5, h(X) = 0.1 + 0.8*X in [0.1, 0.9]
    # Detector channel: Y = X with prob 0.75, flip with prob 0.25; bridge g(Y) = 0.3 + 0.4*Y in [0.3, 0.7]
    # Conditional residual r(X) = h(X) - E[g(Y)|X]:
    #   X=0: E[g|0] = 0.75*0.3 + 0.25*0.7 = 0.40 -> r(0) = 0.1 - 0.40 = -0.30
    #   X=1: E[g|1] = 0.25*0.3 + 0.75*0.7 = 0.60 -> r(1) = 0.9 - 0.60 = +0.30
    # Worst-case tilt in P_B: w(X) = 1 + B*(2X-1) -> P_adv(X=1) = 0.5*(1 + B), D_chi2(P_adv||P_0) = B^2 EXACT!
    # E_{P_adv}[h] = 0.5 + 0.4*B = 0.6504; set P_ref = P_adv so Delta = 0 EXACTLY on the boundary!
    m_tr, m_ce, nQ_tr, nQ_ce, nR_ce = 400, 1200, 300, 900, 800
    g_lo, g_hi = 0.3, 0.7

    def draw_xy(p1, n):
        x = (rng.random(n) < p1).astype(float)
        h = 0.1 + 0.8 * x
        y1 = np.where(rng.random(n) < 0.75, x, 1.0 - x)
        y2 = np.where(rng.random(n) < 0.75, x, 1.0 - x)
        return h, 0.3 + 0.4 * y1, 0.3 + 0.4 * y2

    out = {}
    for case, p_tgt, p_ref, B_use in (
        ("sharp_null_B0", 0.5, 0.5, 0.0),
        ("sharp_null_B376", 0.5, 0.5, B),
        ("boundary_adv_pos_B376", 0.5 * (1.0 + B), 0.5 * (1.0 + B), B),
        ("boundary_adv_neg_B376", 0.5 * (1.0 - B), 0.5 * (1.0 - B), B),
    ):
        # Single frozen training draw (or fresh per-rep; fresh per-rep tests unconditional validity!)
        for mode in ("k1", "k2"):
            false_1s = 0
            cov_2s = 0
            # Vectorize across batches? Keep crisp loop on moderate m_ce (10k reps takes ~4s if we freeze a,D once!)
            # Freeze a, D on independent pilot training draw (satisfies exact conditional & unconditional validity!)
            h_tr, g1_tr, g2_tr = draw_xy(0.5, m_tr)
            _, gq_tr, _ = draw_xy(p_tgt, nQ_tr)
            # Precompute frozen (a, D, c_S, c_G, c_H, M_S, mu_tr) for both signs and both alphas
            configs = {}
            for alpha in (0.05, 0.10):
                delta = alpha / 2.0
                for sname, s in (("upper", 1.0), ("lower", -1.0)):
                    G_tr, M_G = s * gq_tr, (g_hi if s > 0 else -g_lo)
                    H_tr, M_H = -s * h_tr, (0.0 if s > 0 else 1.0)
                    R1_tr = s * (h_tr - g1_tr)
                    R2_tr = R1_tr if mode == "k1" else s * (h_tr - g2_tr)
                    R_min = (0.0 - g_hi) if s > 0 else (-1.0 + g_lo)
                    R_max = (1.0 - g_lo) if s > 0 else (0.0 + g_hi)
                    mu_tr = float(np.clip(0.5 * np.mean(R1_tr + R2_tr), R_min, R_max))
                    H_R = max(R_max - mu_tr, mu_tr - R_min)
                    best_p, best_c = np.inf, None
                    cands = [1e-4] if B_use == 0.0 else _quadratic_candidates(R1_tr, R2_tr, mu_tr, B_use, H_R, m_ce, delta)
                    for a in cands:
                        S_tr = R1_tr + a * ((R1_tr - mu_tr) ** 2) if mode == "k1" else 0.5 * (R1_tr + R2_tr) + a * (R1_tr - mu_tr) * (R2_tr - mu_tr)
                        M_S = R_max + a * (H_R ** 2)
                        D, c_S, c_G, c_H, pe = _tune_coupled_bet_3stream(S_tr, float(np.mean(S_tr)), M_S, G_tr, M_G, H_tr, M_H, m_ce, nQ_ce, nR_ce, delta, exact_ll=True)
                        pred = (0.0 if B_use == 0.0 else (B_use * B_use) / (4.0 * a)) + pe
                        if pred < best_p:
                            best_p, best_c = pred, (a, D, c_S, c_G, c_H, M_S, mu_tr)
                    configs[(alpha, sname)] = best_c

            # Evaluate n_rep independent certification draws in vectorized batches of 200
            batch = 200
            for i0 in range(0, n_rep, batch):
                nb = min(batch, n_rep - i0)
                x0 = (rng.random((nb, m_ce)) < 0.5).astype(float)
                h0 = 0.1 + 0.8 * x0
                g1 = 0.3 + 0.4 * np.where(rng.random((nb, m_ce)) < 0.75, x0, 1.0 - x0)
                g2 = g1 if mode == "k1" else (0.3 + 0.4 * np.where(rng.random((nb, m_ce)) < 0.75, x0, 1.0 - x0))
                xq = (rng.random((nb, nQ_ce)) < p_tgt).astype(float)
                gq = 0.3 + 0.4 * np.where(rng.random((nb, nQ_ce)) < 0.75, xq, 1.0 - xq)
                hr = 0.1 + 0.8 * (rng.random((nb, nR_ce)) < p_ref).astype(float)

                def eval_u(alpha, sname):
                    s = 1.0 if sname == "upper" else -1.0
                    delta = alpha / 2.0
                    a, D, c_S, c_G, c_H, _, mu_tr = configs[(alpha, sname)]
                    R1 = s * (h0 - g1)
                    R2 = R1 if mode == "k1" else s * (h0 - g2)
                    S = R1 + a * ((R1 - mu_tr) ** 2) if mode == "k1" else 0.5 * (R1 + R2) + a * (R1 - mu_tr) * (R2 - mu_tr)
                    G = s * gq
                    H = -s * hr
                    ll = (
                        np.log1p((D / m_ce) * (c_S - S)).sum(axis=1)
                        + np.log1p((D / nQ_ce) * (c_G - G)).sum(axis=1)
                        + np.log1p((D / nR_ce) * (c_H - H)).sum(axis=1)
                    )
                    bias_t = 0.0 if B_use == 0.0 else (B_use * B_use) / (4.0 * a)
                    return bias_t + c_S + c_G + c_H + (np.log(1.0 / delta) - ll) / D

                lo1s = -eval_u(0.10, "lower")
                lo2s = -eval_u(0.05, "lower")
                hi2s = eval_u(0.05, "upper")
                false_1s += int(np.sum(lo1s > 0.0))
                cov_2s += int(np.sum((lo2s <= 0.0) & (0.0 <= hi2s)))

            out[f"{case}_{mode}"] = {
                "n_rep": int(n_rep),
                "false_excl_1s": int(false_1s),
                "false_excl_1s_rate": float(false_1s / n_rep),
                "cov_2s": int(cov_2s),
                "cov_2s_rate": float(cov_2s / n_rep),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    t0 = time.time()
    merged_dir = args.merged_dir.resolve()
    out_dir = args.out_dir.resolve()

    # Pool disjointness & SHA-256 provenance audit
    cache_files = {
        "nom": ("g4_py8_nom_32k.npz", True),
        "r1": ("g4_py8_r1_10k.npz", False),
        "a14": ("g4_py8_a14_5k.npz", False),
        "hw7": ("g4_hw7_pair_10k.npz", True),
        "zw": ("g4_py8_zw_5k.npz", False),
    }
    pools = {k: load_cache(merged_dir / fn, paired) for k, (fn, paired) in cache_files.items()}
    pool_audit = audit_pools(pools)
    pool_counts = {k: int(len(v["X"])) for k, v in pools.items()}
    sha = {fn: cache_digest(merged_dir / fn) for _, (fn, _) in cache_files.items()}
    for src_p in (
        Path(__file__),
        REPO_ROOT / "src" / "inpac_certifier_core.py",
        REPO_ROOT / "src" / "luoshen_checks.py",
    ):
        sha[src_p.name] = hashlib.sha256(src_p.read_bytes()).hexdigest()
    del pools

    print(f"[1/4] Pool audit passed: {pool_counts}, descriptor_overlap={pool_audit['descriptor_overlap']}", flush=True)

    # Synthetic 10,000-rep adversarial coverage verification (both +r and -r boundary tilts)
    synth = run_synthetic_3stream_check(n_rep=10000)
    print(f"[2/4] 10,000-rep synthetic check complete ({time.time()-t0:.1f}s): "
          f"boundary_adv_pos_k2 false_1s={synth['boundary_adv_pos_B376_k2']['false_excl_1s']}/10000, "
          f"boundary_adv_neg_k2 false_1s={synth['boundary_adv_neg_B376_k2']['false_excl_1s']}/10000, "
          f"cov_2s={synth['boundary_adv_neg_B376_k2']['cov_2s']}/10000", flush=True)

    # Zero-overlap 2-fold non-overlapping check
    twofold = run_zero_overlap_twofold(merged_dir)
    print(f"[3/4] Zero-overlap 2-fold control complete ({time.time()-t0:.1f}s).", flush=True)

    # Full parallel multi-split Geant4 study
    tasks = []
    for det in ("pf", "calo"):
        for mu in (40, 140, 200):
            for ts in range(0, args.n_trials, args.chunk_size):
                tasks.append((det, mu, ts, min(args.n_trials, ts + args.chunk_size), str(merged_dir)))
    all_rows, all_mod = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx_done, res in enumerate(ex.map(_run_chunk, tasks), 1):
            all_rows.extend(res["rows"])
            all_mod.extend(res["modular_rows"])
            if idx_done % 5 == 0 or idx_done == len(tasks):
                print(f"  completed {idx_done}/{len(tasks)} chunks ({time.time()-t0:.1f}s)", flush=True)

    agg = summarize_results(all_rows, all_mod, args.n_trials)
    payload = {
        "meta": {
            "scope": (
                "Retrospective reanalysis of cached standalone Geant4 11.2.0 (FTFP_BERT) pools "
                "(zero extra Geant4 showers). Within every split, detector MC (nom[2000:]), "
                "experimental target Q, and independent truth-level QCD reference R_ref share zero "
                "rows or truth descriptors; across the 100 splits, pools are reused so split frequencies "
                "are descriptive summaries, supplemented by a strictly non-overlapping 2-fold control."
            ),
            "B_qcd": B_QCD,
            "n_trials": int(args.n_trials),
            "n_ref_py8": int(N_REF_PY8),
            "n_ref_a14": int(pool_counts["a14"]),
            "n_ref_hw7": int(pool_counts["hw7"]),
            "n_tgt": int(N_TGT),
            "f_w_alt": 0.15,
            "alpha_nominal": 0.05,
            "modular_split": {"alpha_cert": 0.045, "alpha_ref": 0.005},
            "elapsed_sec": float(time.time() - t0),
        },
        "pool_counts": pool_counts,
        "pool_audit": pool_audit,
        "sha256": sha,
        "synthetic_10k_check": synth,
        "zero_overlap_twofold": twofold,
        **agg,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", payload)
    csv_path = out_dir / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n[4/4] DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    print("Global ledger:", json.dumps(agg["global_ledger"], indent=2), flush=True)


if __name__ == "__main__":
    main()
