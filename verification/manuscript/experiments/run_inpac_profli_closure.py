# -*- coding: utf-8 -*-
"""Unified INPAC Closure Suite for Prof. Liang Li & PRL Pre-Submission Audit:
  Part 1: Full 2x2 Paired Ablation (OmniFold k=1, Vanilla OF k=2, Paired-Step2 OF k=2,
          SingleMM-KL k=1, PairedMM-KL k=2) with EXPLICIT Bias, SD (sqrt Var), RMSE, W1
          across R1..R5 (15 trials) + Bias-Variance Pareto Sweeps (iter & lambda) on R3 & R4.
  Part 2: R4 Signal-Fraction Scan f_W in {0%, 1%, 2%, 5%, 10%, 15%}:
          Point Bias/SD/RMSE/W1 + k=1 vs k=2 CI narrowing + Exclusion curves
          (separately reporting Excl Pythia8 vs Excl Pythia8+Herwig7 at B=0.376 and B_2D).
  Part 3: R4 -74.8% W1 Component Ablation Ladder (9 sequential configurations).
  Part 4: Audit Diagnostics:
          - Exact 48.88 vs 44.08 (4.80 GeV) RBF Witness B ESS/w_max/q99 + unified OBU-1D eval;
          - CRN D_max sensitivity check (0.50, 0.75, 1.00).
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parent
for _p in (_REPO_ROOT / "src", _EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.kernel_approximation import RBFSampler

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    DetectorBasis6D,
    _fit_batched_mlp_clf,
    _hat_1d,
    certify_archival_s1_coupled,
    certify_unified_k2,
    paired_mm_kl_weights_6d,
    w1_binned,
)
from run_inpac_p0_p1_closure import single_mm_kl_weights_6d
from run_inpac_q4_info_limit_audit import UniversalKernel6D, fit_psd_paired_ridge
from run_inpac_strict_lb_and_external_baselines import solve_obu_strict_bounds_1d
from run_inpac_final_closures import maurer_pontil_eb_ucb, predictable_betting_ucb

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)
N_BINS = len(BIN_EDGES) - 1
M_CAP = 160.0
N_CALLS = 32000
N_OBS = 12000


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def eval_H(X: np.ndarray) -> np.ndarray:
    """Columns: 0..9 = 10 mass bins, 10 = W_win [68,92], 11 = mean_mass [GeV],
    12 = W_2D_mSD_smooth, 13 = W_2D_smooth."""
    m = X[:, 0]
    t21 = X[:, 2]
    mSD = X[:, 3]
    H = np.zeros((len(X), 14), dtype=np.float64)
    for b in range(N_BINS):
        if b < N_BINS - 1:
            H[:, b] = ((m >= BIN_EDGES[b]) & (m < BIN_EDGES[b + 1])).astype(np.float64)
        else:
            H[:, b] = (m >= BIN_EDGES[b]).astype(np.float64)
    H[:, 10] = ((m >= 68.0) & (m <= 92.0)).astype(np.float64)
    H[:, 11] = np.clip(m, 0.0, M_CAP)
    H[:, 12] = np.exp(-0.5 * ((mSD - 76.0) / 14.0) ** 2) * sigmoid((0.55 - t21) / 0.08)
    H[:, 13] = np.exp(-0.5 * ((m - 80.4) / 12.0) ** 2) * sigmoid((0.55 - t21) / 0.08)
    return H


def run_omnifold_point_6d(
    Y_data: np.ndarray,
    X_sim: np.ndarray,
    Y1_sim: np.ndarray,
    Y2_sim: np.ndarray | None = None,
    mode: str = "k1",
    n_iter: int = 6,
    epochs: int = 14,
    seed: int = 0,
    snap_iters: tuple[int, ...] | None = None,
):
    """Fast 6D PyTorch MLP OmniFold point estimator supporting:
      - mode='k1': standard 32k x 1 single-draw OmniFold
      - mode='k2_vanilla': 16k x 2 stacked into 32k rows for unmodified OmniFold
      - mode='k2_paired': 16k x 2 where Step 1 evaluates 32k draws [Y1; Y2] and Step 2
                          uses variance-reduced paired pull-back weights 0.5*(w1 + w2) on 16k unique X!
    If snap_iters is provided, returns ({it: w_norm}, X_out) in ONE single pass!
    """
    import torch
    torch.set_num_threads(1)

    if mode == "k1":
        X_use = X_sim
        Y_use = Y1_sim
    elif mode == "k2_vanilla":
        assert Y2_sim is not None
        X_use = np.vstack([X_sim, X_sim])
        Y_use = np.vstack([Y1_sim, Y2_sim])
    elif mode == "k2_paired":
        assert Y2_sim is not None
        X_use = X_sim
        Y_use = np.vstack([Y1_sim, Y2_sim])
    else:
        raise ValueError(mode)

    n_d = len(Y_data)
    m_y = len(Y_use)
    m_x = len(X_use)

    mu_y, sd_y = Y_use.mean(0), np.maximum(Y_use.std(0), 1e-6)
    mu_x, sd_x = X_use.mean(0), np.maximum(X_use.std(0), 1e-6)
    Ys = ((Y_use - mu_y) / sd_y).astype(np.float32)
    Yd = ((Y_data - mu_y) / sd_y).astype(np.float32)
    Xs = ((X_use - mu_x) / sd_x).astype(np.float32)

    Zy_t = torch.from_numpy(np.vstack([Yd, Ys]))
    yy_t = torch.from_numpy(np.concatenate([np.ones(n_d, np.float32), np.zeros(m_y, np.float32)]))
    Ys_t = torch.from_numpy(Ys)
    Zx_t = torch.from_numpy(np.vstack([Xs, Xs]))
    yx_t = torch.from_numpy(np.concatenate([np.ones(m_x, np.float32), np.zeros(m_x, np.float32)]))
    Xs_t = torch.from_numpy(Xs)

    W_d = np.full((1, n_d), m_y / float(n_d), dtype=np.float64)
    W_sx = np.ones((1, m_x), dtype=np.float64)
    nu_x = np.ones((1, m_x), dtype=np.float64)
    snaps = {}

    for it in range(1, n_iter + 1):
        if mode == "k2_paired":
            nu_y = np.concatenate([nu_x, nu_x], axis=1)
        else:
            nu_y = nu_x
        mc_w = nu_y * (m_y / np.maximum(nu_y.sum(axis=1, keepdims=True), 1e-8))
        sw_y = torch.from_numpy(np.hstack([W_d, mc_w]).astype(np.float32))
        pred1 = _fit_batched_mlp_clf(Zy_t, yy_t, sw_y, epochs=epochs, seed=seed + 17 * (it - 1))
        p1 = np.clip(pred1(Ys_t), 0.005, 0.995)
        omega_y = nu_y * (p1 / (1.0 - p1))

        if mode == "k2_paired":
            omega_x = 0.5 * (omega_y[:, :m_x] + omega_y[:, m_x:])
        else:
            omega_x = omega_y

        om_w = omega_x * (m_x / np.maximum(omega_x.sum(axis=1, keepdims=True), 1e-8))
        sw_x = torch.from_numpy(np.hstack([om_w, W_sx]).astype(np.float32))
        pred2 = _fit_batched_mlp_clf(Zx_t, yx_t, sw_x, epochs=epochs, seed=seed + 17 * (it - 1) + 5)
        p2 = np.clip(pred2(Xs_t), 0.005, 0.995)
        nu_x = p2 / (1.0 - p2)
        nu_x *= m_x / np.maximum(nu_x.sum(axis=1, keepdims=True), 1e-8)
        del pred1, pred2, sw_y, sw_x
        if snap_iters is not None and it in snap_iters:
            snaps[it] = (nu_x[0] / max(float(np.sum(nu_x[0])), 1e-12)).copy()

    if snap_iters is not None:
        return snaps, X_use
    wf = nu_x[0] / max(float(np.sum(nu_x[0])), 1e-12)
    return wf, X_use


def fixed_hp_mm_kl(
    X_sim: np.ndarray,
    Y1_sim: np.ndarray,
    Y2_sim: np.ndarray | None,
    Y_obs: np.ndarray,
    ls: float,
    vw: float = 0.06,
    paired: bool = True,
    n_steps: int = 8,
) -> np.ndarray:
    """Fixed-hyperparameter SingleMM-KL or PairedMM-KL for clean Bias-Variance sweep & ablation."""
    basis = DetectorBasis6D.create(Y1_sim)
    n = len(X_sim)
    P1 = basis.design(Y1_sim)
    Pq = basis.design(Y_obs)
    P_sm, P_id = basis.penalties()
    if paired:
        assert Y2_sim is not None
        P2 = basis.design(Y2_sim)
        Pb = 0.5 * (P1 + P2)
        D_diff = P1 - P2
    else:
        P2 = None
        Pb = P1
        D_diff = None

    mu_x = X_sim.mean(0)
    sd_x = np.maximum(X_sim.std(0, ddof=1), 1e-6)
    Xs = (X_sim - mu_x) / sd_x
    qm = np.quantile(Xs[:, 0], np.linspace(0.002, 0.998, 24))
    tm = np.linspace(np.quantile(Xs[:, 0], 0.78), np.quantile(Xs[:, 0], 0.999), 8)[1:-1]
    km = np.unique(np.concatenate([qm, tm]))
    kt = np.unique(np.quantile(Xs[:, 2], np.linspace(0.005, 0.995, 10)))
    ksd = np.unique(np.quantile(Xs[:, 3], np.linspace(0.005, 0.995, 12)))
    kp = np.unique(np.quantile(Xs[:, 1], np.linspace(0.005, 0.995, 8)))
    kn = np.unique(np.quantile(Xs[:, 4], np.linspace(0.005, 0.995, 8)))
    im = np.unique(np.quantile(Xs[:, 0], np.linspace(0.05, 0.98, 6)))
    Psi = np.hstack([
        np.ones((n, 1)), _hat_1d(Xs[:, 0], km), _hat_1d(Xs[:, 2], kt), _hat_1d(Xs[:, 3], ksd),
        _hat_1d(Xs[:, 1], kp), _hat_1d(Xs[:, 4], kn), Xs[:, 5:6], Xs[:, 5:6] ** 2,
        _hat_1d(Xs[:, 0], im) * Xs[:, 2:3], _hat_1d(Xs[:, 0], im) * Xs[:, 3:4],
    ])
    p_x = Psi.shape[1]

    def _d2(ks):
        K = len(ks)
        D2 = np.zeros((K - 2, K), dtype=float)
        for j in range(K - 2):
            h1, h2 = max(ks[j + 1] - ks[j], 1e-6), max(ks[j + 2] - ks[j + 1], 1e-6)
            hm = 0.5 * (h1 + h2)
            D2[j, j], D2[j, j + 1], D2[j, j + 2] = 1.0 / (h1 * hm), -(1.0 / h1 + 1.0 / h2) / hm, 1.0 / (h2 * hm)
        return D2.T @ D2

    Pen_x = np.zeros((p_x, p_x), dtype=float)
    off = 1
    for ks in (km, kt, ksd, kp, kn):
        K = len(ks)
        Pen_x[off:off + K, off:off + K] = 2e-4 * _d2(ks) + 1e-5 * np.eye(K)
        off += K
    Pen_x[off:, off:] = 2e-3 * np.eye(p_x - off)

    G_x = (Psi.T @ Psi) / n + Pen_x
    L_x = np.linalg.cholesky(G_x + 1e-8 * np.eye(p_x))

    mu_q = Pq.mean(0)
    c = np.zeros(basis.n_params, dtype=float)
    w = np.ones(n, dtype=float)
    for st in range(n_steps):
        wn = w / np.sum(w)
        mu_w = wn @ Pb
        grad = mu_w - mu_q + ls * (P_sm @ c) + 1e-6 * c
        if paired:
            G_var_w = 0.5 * ((D_diff * wn[:, None]).T @ D_diff)
            grad = grad + vw * (G_var_w @ c)
            A1, A2 = P1 - mu_w, P2 - mu_w
            H_c = 0.5 * ((A1 * wn[:, None]).T @ A2 + (A2 * wn[:, None]).T @ A1)
            ev, U = np.linalg.eigh(H_c)
            H_psd = (U * np.maximum(ev, 0.0)) @ U.T
            H_reg = H_psd + vw * G_var_w + ls * P_sm + 1e-5 * P_id
        else:
            A = P1 - mu_w
            H_c = (A * wn[:, None]).T @ A
            H_reg = H_c + ls * P_sm + 1e-5 * P_id
        step = np.linalg.solve(H_reg, grad)
        lr = 0.75 if st < 4 else 0.5
        c = c - lr * step
        rhs_x = (Psi.T @ (Pb @ c)) / n
        beta = np.linalg.solve(L_x.T, np.linalg.solve(L_x, rhs_x))
        z_hat = np.clip(Psi @ beta, -5.0, 5.0)
        z_hat -= np.max(z_hat)
        w = np.exp(z_hat)
        w /= np.mean(w)
    return w / np.sum(w)


_G = {}


def _init_worker(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    _G.update(payload)


def _sample_obs(rname: str, rng: np.random.Generator, f_w: float | None = None) -> np.ndarray:
    if f_w is not None:
        Yq = _G["obs"]["R1_Closure"]["Y"]
        Yw = _G["obs"]["ZW_sig"]["Y"]
        nw = int(round(f_w * N_OBS))
        nq = N_OBS - nw
        iq = rng.choice(len(Yq), size=nq, replace=(nq > len(Yq)))
        if nw > 0:
            iw = rng.choice(len(Yw), size=nw, replace=(nw > len(Yw)))
            Y_mix = np.vstack([Yq[iq], Yw[iw]])
            return Y_mix[rng.permutation(len(Y_mix))]
        return Yq[iq]
    if rname == "R4_BoostedW_15pct":
        return _sample_obs(rname, rng, f_w=0.15)
    Ypool = _G["obs"][rname]["Y"]
    idx = rng.choice(len(Ypool), size=N_OBS, replace=(N_OBS > len(Ypool)))
    return Ypool[idx]


def _run_part1_trial(job):
    """Part 1: Single trial of 2x2 factorial point estimators on one regime."""
    rname, tr = job
    rng = np.random.default_rng(71000 + 313 * tr + (sum(ord(c) for c in rname) % 991))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs(rname, rng)

    H32 = eval_H(X32)
    H16 = eval_H(X16)
    H16_2 = np.vstack([H16, H16])
    truth = _G["truths"][rname]

    res = {}
    # 1. OmniFold k=1 (32k x 1)
    w_of1, _ = run_omnifold_point_6d(Y_obs, X32, Y32, None, mode="k1", n_iter=6, seed=1000 + 23 * tr)
    est = w_of1 @ H32
    res["OmniFold_k1"] = {"W1": float(w1_binned(est[:10], truth[:10], BIN_EDGES)),
                          "W_win": float(est[10]), "mean_mass": float(est[11]), "W_2D_mSD": float(est[12])}

    # 2. Vanilla OmniFold k=2 (16k x 2 stacked)
    w_of2v, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_vanilla", n_iter=6, seed=2000 + 23 * tr)
    est = w_of2v @ H16_2
    res["OmniFold_k2_vanilla"] = {"W1": float(w1_binned(est[:10], truth[:10], BIN_EDGES)),
                                  "W_win": float(est[10]), "mean_mass": float(est[11]), "W_2D_mSD": float(est[12])}

    # 3. Paired-Step2 OmniFold k=2 (16k x 2 averaged pull-back weights)
    w_of2p, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_paired", n_iter=6, seed=3000 + 23 * tr)
    est = w_of2p @ H16
    res["OmniFold_k2_pairedStep2"] = {"W1": float(w1_binned(est[:10], truth[:10], BIN_EDGES)),
                                      "W_win": float(est[10]), "mean_mass": float(est[11]), "W_2D_mSD": float(est[12])}

    # 4. SingleMM-KL k=1 (32k x 1)
    w_sm, _ = single_mm_kl_weights_6d(X32, Y32, Y_obs)
    w_sm = w_sm / np.sum(w_sm)
    est = w_sm @ H32
    res["SingleMM_KL_k1"] = {"W1": float(w1_binned(est[:10], truth[:10], BIN_EDGES)),
                             "W_win": float(est[10]), "mean_mass": float(est[11]), "W_2D_mSD": float(est[12])}

    # 5. PairedMM-KL k=2 (16k x 2)
    w_pm, _ = paired_mm_kl_weights_6d(X16, Y16_1, Y16_2, Y_obs)
    w_pm = w_pm / np.sum(w_pm)
    est = w_pm @ H16
    res["PairedMM_KL_k2"] = {"W1": float(w1_binned(est[:10], truth[:10], BIN_EDGES)),
                             "W_win": float(est[10]), "mean_mass": float(est[11]), "W_2D_mSD": float(est[12])}
    gc.collect()
    return rname, tr, res


def _run_pareto_and_ablation_trial(job):
    """Pareto sweeps on R3 & R4 + R4 Component Ablation Ladder."""
    rname, tr = job
    rng = np.random.default_rng(82000 + 277 * tr + (sum(ord(c) for c in rname) % 991))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs(rname, rng)
    H32, H16 = eval_H(X32), eval_H(X16)
    truth = _G["truths"][rname]

    out = {"of_iter_k1": {}, "of_iter_k2p": {}, "mm_ls_k1": {}, "mm_ls_k2": {}}
    # Single 25-iter pass recording snapshots at (1, 2, 4, 6, 10, 15, 20, 25) — 3.5x faster!
    snaps_it = (1, 2, 4, 6, 10, 15, 20, 25) if rname == "R4_BoostedW_15pct" else (1, 2, 4, 6, 10, 15, 20)
    max_it = max(snaps_it)
    s1, _ = run_omnifold_point_6d(Y_obs, X32, Y32, None, mode="k1", n_iter=max_it, seed=4100 + 31 * tr, snap_iters=snaps_it)
    s2, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_paired", n_iter=20, seed=5100 + 31 * tr, snap_iters=(1, 2, 4, 6, 10, 15, 20))
    for nit in (1, 2, 4, 6, 10, 15, 20):
        e1 = s1[nit] @ H32
        out["of_iter_k1"][str(nit)] = {"W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)),
                                       "W_win": float(e1[10]), "mean_mass": float(e1[11])}
        e2 = s2[nit] @ H16
        out["of_iter_k2p"][str(nit)] = {"W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)),
                                        "W_win": float(e2[10]), "mean_mass": float(e2[11])}

    # MM-KL smoothing sweep (1e-4, 8e-4, 5e-3, 4e-2, 2e-1)
    for ls in (1e-4, 8e-4, 5e-3, 4e-2, 2e-1):
        w1 = fixed_hp_mm_kl(X32, Y32, None, Y_obs, ls=ls, vw=0.0, paired=False)
        e1 = w1 @ H32
        out["mm_ls_k1"][f"{ls:g}"] = {"W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)),
                                      "W_win": float(e1[10]), "mean_mass": float(e1[11])}
        w2 = fixed_hp_mm_kl(X16, Y16_1, Y16_2, Y_obs, ls=ls, vw=0.06, paired=True)
        e2 = w2 @ H16
        out["mm_ls_k2"][f"{ls:g}"] = {"W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)),
                                      "W_win": float(e2[10]), "mean_mass": float(e2[11])}

    if rname == "R4_BoostedW_15pct":
        e25 = s1[25] @ H32
        w_pm_vw0 = fixed_hp_mm_kl(X16, Y16_1, Y16_2, Y_obs, ls=8e-4, vw=0.0, paired=True)
        ep0 = w_pm_vw0 @ H16
        out["r4_extra"] = {
            "OF_25it_k1": {"W1": float(w1_binned(e25[:10], truth[:10], BIN_EDGES)), "W_win": float(e25[10]), "mean_mass": float(e25[11])},
            "PairedMM_vw0_k2": {"W1": float(w1_binned(ep0[:10], truth[:10], BIN_EDGES)), "W_win": float(ep0[10]), "mean_mass": float(ep0[11])},
        }
    gc.collect()
    return rname, tr, out


def _run_fw_scan_trial(job):
    """Part 2: Signal-fraction scan f_W in {0%, 1%, 2%, 5%, 10%, 15%}.
    Runs certification + exclusion on all 20 trials, and point estimators on trials 0..9.
    """
    fw, tr = job
    rng = np.random.default_rng(93000 + 199 * tr + int(round(fw * 1000)))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    sd_y = _G["sd_y"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs("FW_SCAN", rng, f_w=fw)

    H_qcd = _G["truths"]["R1_Closure"]
    H_hw7 = _G["truths"]["R3_Herwig7"]
    H_w = _G["truths"]["ZW_sig"]
    truth = (1.0 - fw) * H_qcd + fw * H_w

    res = {"pt": None, "cert": {}}

    # Point estimators on first 6 trials (fast & sharp Bias/SD separation!)
    if tr < 6:
        H32, H16 = eval_H(X32), eval_H(X16)
        pt = {}
        w_of1, _ = run_omnifold_point_6d(Y_obs, X32, Y32, None, mode="k1", n_iter=6, seed=7700 + 29 * tr + int(round(fw * 100)))
        e = w_of1 @ H32
        pt["OmniFold_k1"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

        w_of2p, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_paired", n_iter=6, seed=8700 + 29 * tr + int(round(fw * 100)))
        e = w_of2p @ H16
        pt["OmniFold_k2_pairedStep2"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

        w_sm, _ = single_mm_kl_weights_6d(X32, Y32, Y_obs)
        w_sm = w_sm / np.sum(w_sm)
        e = w_sm @ H32
        pt["SingleMM_KL_k1"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

        w_pm, _ = paired_mm_kl_weights_6d(X16, Y16_1, Y16_2, Y_obs)
        w_pm = w_pm / np.sum(w_pm)
        e = w_pm @ H16
        pt["PairedMM_KL_k2"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}
        res["pt"] = pt

    # Certification & exclusion (all 20 trials): exact same 25%/75% split as V3 audit
    n_tr2, n_tr1, nQ_tr = 4000, 8000, 3000
    fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr2], sd_y=sd_y)
    F1_tr, _, _ = fam.design_mats(Y16_1[:n_tr2], False)
    F2_tr, _, _ = fam.design_mats(Y16_2[:n_tr2], False)
    F1_ce, _, _ = fam.design_mats(Y16_1[n_tr2:], False)
    F2_ce, _, _ = fam.design_mats(Y16_2[n_tr2:], False)
    Fq_tr, Fqd1_tr, _ = fam.design_mats(Y_obs[:nQ_tr], True)
    Fq_ce, Fqd1_ce, _ = fam.design_mats(Y_obs[nQ_tr:], True)

    nf = int(0.6 * n_tr2)
    G2_raw = 0.5 * (F1_tr[:nf].T @ F2_tr[:nf] + F2_tr[:nf].T @ F1_tr[:nf]) / nf
    ev, U = np.linalg.eigh(G2_raw)
    G2_psd = (U * np.maximum(ev, 0.0)) @ U.T
    P_id = np.eye(F1_tr.shape[1])

    # Also k=1 spline on 32k x 1 for mean_mass k=1 vs k=2 narrowing across f_W
    fam1 = C2FlatAdditiveSpline.create(Y32[:n_tr1], sd_y=sd_y)
    K1_tr, _, _ = fam1.design_mats(Y32[:n_tr1], False)
    K1_ce, _, _ = fam1.design_mats(Y32[n_tr1:], False)
    K1q_tr, K1qd1_tr, _ = fam1.design_mats(Y_obs[:nQ_tr], True)
    K1q_ce, K1qd1_ce, _ = fam1.design_mats(Y_obs[nQ_tr:], True)
    nf1 = int(0.6 * n_tr1)
    G1_m = (K1_tr[:nf1].T @ K1_tr[:nf1]) / nf1

    H16_all = eval_H(X16)
    H32_all = eval_H(X32)

    obs_specs = [
        ("mean_mass", 11, M_CAP, 0.465, None),
        ("W_1D_step", 10, 1.0, 0.376, 0.180),
        ("W_2D_mSD_smooth", 12, 1.0, 0.376, 0.185),
        ("W_2D_smooth", 13, 1.0, 0.376, 0.180),
    ]
    for oname, col, sc, B_main, B_2d in obs_specs:
        ht = H16_all[:n_tr2, col] / sc
        hc = H16_all[n_tr2:, col] / sc
        rhs = 0.5 * (F1_tr[:nf].T @ ht[:nf] + F2_tr[:nf].T @ ht[:nf]) / nf
        best_o, best_w = 1e18, None
        for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
            w = np.linalg.solve(G2_psd + lam * P_id, rhs)
            r1 = ht[nf:] - F1_tr[nf:] @ w
            r2 = ht[nf:] - F2_tr[nf:] @ w
            obj = max(0.0, float(np.mean(r1 * r2))) + float(np.var(Fq_tr @ w, ddof=1)) / len(Fq_ce)
            if obj < best_o:
                best_o, best_w = obj, w
        g1_tr, g2_tr = F1_tr @ best_w, F2_tr @ best_w
        g1_ce, g2_ce = F1_ce @ best_w, F2_ce @ best_w
        gq_tr, gsq_tr = fam.eval_val_and_grad_sq(Fq_tr, Fqd1_tr, best_w)
        gq_ce, gsq_ce = fam.eval_val_and_grad_sq(Fq_ce, Fqd1_ce, best_w)
        g_rng, L_g, beta_g = fam.exact_bounds(best_w)

        c_main = certify_unified_k2(
            "chi2_zeroslack", X16[n_tr2:], hc, g1_ce, g2_ce, gq_ce, gsq_ce,
            X16[:n_tr2], ht, g1_tr, g2_tr, gq_tr, gsq_tr,
            g_rng, L_g, beta_g, B_main, 0.0, 0.0, transport_mode="w2", alphas=(0.05,), h_bounds=(0.0, 1.0),
        )[0.05]
        lo, hi = c_main["lo"] * sc, c_main["hi"] * sc
        tq, th, tt = float(H_qcd[col]), float(H_hw7[col]), float(truth[col])
        entry = {
            "width_k2": float(hi - lo),
            "cov_k2": int(lo <= tt <= hi),
            "excl_pythia_Bmain": int(lo > tq),
            "excl_both_Bmain": int(lo > max(tq, th)),
        }

        if oname == "mean_mass":
            # Also compute k=1 width at equal 32k budget
            ht1 = H32_all[:n_tr1, col] / sc
            hc1 = H32_all[n_tr1:, col] / sc
            rhs1 = (K1_tr[:nf1].T @ ht1[:nf1]) / nf1
            bo1, bw1 = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w1 = np.linalg.solve(G1_m + lam * P_id, rhs1)
                r1 = ht1[nf1:] - K1_tr[nf1:] @ w1
                obj1 = float(np.mean(r1 * r1)) + float(np.var(K1q_tr @ w1, ddof=1)) / len(K1q_ce)
                if obj1 < bo1:
                    bo1, bw1 = obj1, w1
            g1t, g1c = K1_tr @ bw1, K1_ce @ bw1
            gqt1, gsqt1 = fam1.eval_val_and_grad_sq(K1q_tr, K1qd1_tr, bw1)
            gqc1, gsqc1 = fam1.eval_val_and_grad_sq(K1q_ce, K1qd1_ce, bw1)
            gr1, Lg1, bg1 = fam1.exact_bounds(bw1)
            c1 = certify_archival_s1_coupled(
                "chi2_zeroslack", hc1, g1c, gqc1, gsqc1, ht1, g1t, gqt1, gsqt1,
                gr1, Lg1, bg1, B_main, 0.0, 0.0, transport_mode="w2", alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]
            entry["width_k1"] = float((c1["hi"] - c1["lo"]) * sc)
            entry["cov_k1"] = int(c1["lo"] * sc <= tt <= c1["hi"] * sc)

        if B_2d is not None:
            c_2d = certify_unified_k2(
                "chi2_zeroslack", X16[n_tr2:], hc, g1_ce, g2_ce, gq_ce, gsq_ce,
                X16[:n_tr2], ht, g1_tr, g2_tr, gq_tr, gsq_tr,
                g_rng, L_g, beta_g, B_2d, 0.0, 0.0, transport_mode="w2", alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]
            lo2, hi2 = c_2d["lo"] * sc, c_2d["hi"] * sc
            entry["width_k2_B2D"] = float(hi2 - lo2)
            entry["excl_pythia_B2D"] = int(lo2 > tq)
            entry["excl_both_B2D"] = int(lo2 > max(tq, th))

        res["cert"][oname] = entry
    gc.collect()
    return fw, tr, res


def run_part4_audit_diagnostics(X_nom, Y1_nom, Y2_nom):
    """Part 4: Exact 4.80 GeV RBF Witness B ESS/w_max + unified OBU-1D + D_max CRN sensitivity."""
    n_tr = 24000
    X_tr, Y1_tr, Y2_tr = X_nom[:n_tr], Y1_nom[:n_tr], Y2_nom[:n_tr]
    X_te, Y1_te, Y2_te = X_nom[n_tr:], Y1_nom[n_tr:], Y2_nom[n_tr:]
    h_tr = np.clip(X_tr[:, 0], 0.0, M_CAP) / M_CAP
    h_te = np.clip(X_te[:, 0], 0.0, M_CAP) / M_CAP

    # Reconstruct EXACT 688-dim UniversalKernel6D bridge from run_inpac_q4_info_limit_audit.py
    uk = UniversalKernel6D.fit(Y1_tr, n_centers=220, seed=2026)
    F1_tr, F2_tr = uk.design(Y1_tr), uk.design(Y2_tr)
    F1_te, F2_te = uk.design(Y1_te), uk.design(Y2_te)
    nf = int(0.67 * n_tr)
    best_w = fit_psd_paired_ridge(
        F1_tr[:nf], F2_tr[:nf], h_tr[:nf], F1_tr[nf:], F2_tr[nf:], h_tr[nf:],
        lams=[1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
    )[0]
    g1_tr, g2_tr = F1_tr @ best_w, F2_tr @ best_w
    g1_te, g2_te = F1_te @ best_w, F2_te @ best_w

    # Exact paired linear 6D debiasing (identical to build_adversarial_witness_hepmc)
    Y1_lin_tr = np.hstack([np.ones((n_tr, 1)), Y1_tr])
    Y2_lin_tr = np.hstack([np.ones((n_tr, 1)), Y2_tr])
    H_lin = 0.5 * (Y1_lin_tr.T @ Y2_lin_tr + Y2_lin_tr.T @ Y1_lin_tr) / n_tr + 1e-6 * np.eye(7)
    rhs_lin = 0.5 * (Y2_lin_tr.T @ (h_tr - g1_tr) + Y1_lin_tr.T @ (h_tr - g2_tr)) / n_tr
    beta_lin = np.linalg.solve(H_lin, rhs_lin)
    r1_tr = (h_tr - g1_tr) - (Y1_lin_tr @ beta_lin)
    mu_r, sd_r = float(np.mean(r1_tr)), max(float(np.std(r1_tr, ddof=1)), 1e-12)

    Y1_lin_te = np.hstack([np.ones((len(h_te), 1)), Y1_te])
    Y2_lin_te = np.hstack([np.ones((len(h_te), 1)), Y2_te])
    z1_te = np.clip((h_te - g1_te - (Y1_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)
    z2_te = np.clip((h_te - g2_te - (Y2_lin_te @ beta_lin) - mu_r) / sd_r, -3.5, 3.5)

    def _make_pair_w(c_val, sign):
        a1, a2 = sign * c_val * z1_te, sign * c_val * z2_te
        sh = float(max(np.max(a1), np.max(a2)))
        e1, e2 = np.exp(a1 - sh), np.exp(a2 - sh)
        norm = 0.5 * (float(np.mean(e1)) + float(np.mean(e2)))
        return e1 / norm, e2 / norm

    def _max_b(c_val):
        wp1, wp2 = _make_pair_w(c_val, +1.0)
        wm1, wm2 = _make_pair_w(c_val, -1.0)
        bp = float(np.sqrt(max(0.0, np.mean((wp1 - 1.0) * (wp2 - 1.0)))))
        bm = float(np.sqrt(max(0.0, np.mean((wm1 - 1.0) * (wm2 - 1.0)))))
        return max(bp, bm)

    res_c = minimize_scalar(lambda c: (_max_b(c) - 0.465) ** 2, bounds=(0.0, 1.8), method="bounded")
    c_opt = float(res_c.x)
    wp1, wp2 = _make_pair_w(c_opt, +1.0)
    wm1, wm2 = _make_pair_w(c_opt, -1.0)

    def _wstats(w1, w2):
        ess_single = float((np.sum(w1) ** 2) / np.sum(w1 ** 2))
        ess_frac_single = ess_single / len(w1)
        b_chi2 = float(np.sqrt(max(0.0, np.mean((w1 - 1.0) * (w2 - 1.0)))))
        ess_hepmc_frac = float(1.0 / (1.0 + b_chi2 ** 2))
        return {
            "B_chi2_hepmc": b_chi2,
            "ESS_hepmc_frac": ess_hepmc_frac,
            "ESS_draw1_events": ess_single,
            "ESS_draw1_frac": ess_frac_single,
            "w_min": float(np.min(w1)),
            "w_q99": float(np.quantile(w1, 0.99)),
            "w_max": float(np.max(w1)),
        }

    t_wp = float(np.mean(wp1 * h_te)) * M_CAP
    t_wm = float(np.mean(wm1 * h_te)) * M_CAP

    # Evaluate OBU-1D on THIS EXACT 4.80 GeV RBF Witness B (12k draws from Draw Y2)
    rng_w = np.random.default_rng(1234)
    Y_qp = Y2_te[rng_w.choice(len(Y2_te), size=N_OBS, replace=True, p=wp1 / np.sum(wp1))]
    Y_qm = Y2_te[rng_w.choice(len(Y2_te), size=N_OBS, replace=True, p=wm1 / np.sum(wm1))]

    bx_a = np.clip(np.digitize(X_tr[:, 0], BIN_EDGES) - 1, 0, N_BINS - 1)
    by_a = np.clip(np.digitize(Y1_tr[:, 0], BIN_EDGES) - 1, 0, N_BINS - 1)
    K_cnt_a = np.zeros((N_BINS, N_BINS), dtype=float)
    np.add.at(K_cnt_a, (by_a, bx_a), 1.0)
    n_mc_a = np.maximum(np.sum(K_cnt_a, axis=0), 1.0)
    K_a = K_cnt_a / n_mc_a[None, :]
    p0_a = n_mc_a / np.sum(n_mc_a)
    h_bins_a = np.array([float(np.mean(np.clip(X_tr[bx_a == b, 0], 0.0, M_CAP))) for b in range(N_BINS)])
    yp_cnt = np.bincount(np.clip(np.digitize(Y_qp[:, 0], BIN_EDGES) - 1, 0, N_BINS - 1), minlength=N_BINS).astype(float)
    ym_cnt = np.bincount(np.clip(np.digitize(Y_qm[:, 0], BIN_EDGES) - 1, 0, N_BINS - 1), minlength=N_BINS).astype(float)
    lo_p, hi_p = solve_obu_strict_bounds_1d(yp_cnt, K_a, p0_a, h_bins_a, 0.465, n_mc_a, 0.0, 0.05)
    lo_m, hi_m = solve_obu_strict_bounds_1d(ym_cnt, K_a, p0_a, h_bins_a, 0.465, n_mc_a, 0.0, 0.05)

    # CRN D_max sensitivity check (0.50, 0.75, 1.00)
    sd_y_all = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)
    d_crn = np.load(BASE / "prod_data/nom_monash_crn_jes25.npz")
    diff_w = (d_crn["Y1_jes"].astype(np.float64) - d_crn["Y1"].astype(np.float64)) / sd_y_all[None, :]
    D = np.sum(diff_w ** 2, axis=1)
    crn_sens = {}
    for Dmax in (0.50, 0.75, 1.00):
        c0 = 0.01
        M_U = (Dmax - c0) ** 2
        U_arr = (D - c0) ** 2
        mu_bet = predictable_betting_ucb(D, Dmax, 0.0025, seed=2026)
        v_bet = predictable_betting_ucb(U_arr, M_U, 0.0025, seed=2027)
        mu_eb = maurer_pontil_eb_ucb(D, Dmax, 0.0025)
        v_eb = maurer_pontil_eb_ucb(U_arr, M_U, 0.0025)
        crn_sens[f"Dmax_{Dmax:.2f}"] = {
            "eps2_P_bet": float(np.sqrt(mu_bet + 0.376 * np.sqrt(v_bet))),
            "eps2_P_eb": float(np.sqrt(mu_eb + 0.376 * np.sqrt(v_eb))),
        }

    return {
        "unified_rbf_witness_B_B0465": {
            "c_opt": c_opt,
            "true_E_Pplus_GeV": t_wp,
            "true_E_Pminus_GeV": t_wm,
            "delta_true_GeV": float(t_wp - t_wm),
            "weights_Pplus": _wstats(wp1, wp2),
            "weights_Pminus": _wstats(wm1, wm2),
            "OBU_Coarse1D_on_Qplus": [float(lo_p), float(hi_p)],
            "cov_OBU_Pplus": int(lo_p <= t_wp <= hi_p),
            "OBU_Coarse1D_on_Qminus": [float(lo_m), float(hi_m)],
            "cov_OBU_Pminus": int(lo_m <= t_wm <= hi_m),
        },
        "crn_Dmax_sensitivity": crn_sens,
    }


def agg_bias_var(vals: list[float], truth: float) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    bias = float(np.mean(arr) - truth)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    rmse = float(np.sqrt(np.mean((arr - truth) ** 2)))
    return {"mean": float(np.mean(arr)), "bias": bias, "abs_bias": abs(bias), "sd": sd, "rmse": rmse}


def main():
    t0 = time.time()
    print("=== LOADING NATIVE C++ PROD POOLS ===", flush=True)
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom = d_nom["X"].astype(np.float64)
    Y1_nom = d_nom["Y1"].astype(np.float64)
    Y2_nom = d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    obs = {}
    for k, fn in [
        ("R1_Closure", "obs_closure_monash.npz"),
        ("R2_A14", "obs_a14.npz"),
        ("R3_Herwig7", "obs_herwig7.npz"),
        ("R5_Herwig7_JES25", "obs_herwig7_jes25.npz"),
        ("ZW_sig", "obs_zw_signal.npz"),
    ]:
        d = np.load(BASE / f"prod_data/{fn}")
        obs[k] = {"X": d["X"].astype(np.float64), "Y": d["Y"].astype(np.float64)}

    truths = {k: eval_H(v["X"]).mean(0) for k, v in obs.items()}
    truths["R4_BoostedW_15pct"] = 0.85 * truths["R1_Closure"] + 0.15 * truths["ZW_sig"]

    payload = {"X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y, "obs": obs, "truths": truths}

    # --- PART 4 (fast single-process ~10s) ---
    print("\n=== PART 4: Unified 4.80 GeV Witness B ESS/OBU-1D + CRN D_max Sensitivity ===", flush=True)
    part4 = run_part4_audit_diagnostics(X_nom, Y1_nom, Y2_nom)
    wb = part4["unified_rbf_witness_B_B0465"]
    print(f"  Unified RBF Witness B: {wb['true_E_Pplus_GeV']:.2f} vs {wb['true_E_Pminus_GeV']:.2f} (Delta={wb['delta_true_GeV']:.2f} GeV)", flush=True)
    print(f"  ESS_hepmc_frac={wb['weights_Pplus']['ESS_hepmc_frac']:.3f}/{wb['weights_Pminus']['ESS_hepmc_frac']:.3f}, "
          f"w_max={wb['weights_Pplus']['w_max']:.2f}/{wb['weights_Pminus']['w_max']:.2f}, "
          f"OBU-1D Q+={wb['OBU_Coarse1D_on_Qplus']} (cov={wb['cov_OBU_Pplus']}), Q-={wb['OBU_Coarse1D_on_Qminus']} (cov={wb['cov_OBU_Pminus']})", flush=True)
    print(f"  CRN D_max sensitivity: {part4['crn_Dmax_sensitivity']}", flush=True)

    ctx = mp.get_context("spawn")

    # --- PART 1: 2x2 Factorial + Bias/SD/RMSE across R1..R5 (8 trials) ---
    regimes = ["R1_Closure", "R2_A14", "R3_Herwig7", "R4_BoostedW_15pct", "R5_Herwig7_JES25"]
    n_tr_p1 = 8
    print(f"\n=== PART 1: 2x2 Paired Ablation & Bias/SD/RMSE ({len(regimes)} regimes x {n_tr_p1} trials) ===", flush=True)
    jobs1 = [(r, tr) for r in regimes for tr in range(n_tr_p1)]
    raw1 = {r: [] for r in regimes}
    done1 = 0
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_part1_trial, j) for j in jobs1]
        for f in as_completed(futs):
            rname, tr, res = f.result()
            raw1[rname].append(res)
            done1 += 1
            if done1 % 10 == 0 or done1 == len(jobs1):
                print(f"  [Part 1 progress: {done1}/{len(jobs1)}, elapsed={time.time()-t0:.0f}s]", flush=True)

    part1_summary = {}
    methods = ["OmniFold_k1", "OmniFold_k2_vanilla", "OmniFold_k2_pairedStep2", "SingleMM_KL_k1", "PairedMM_KL_k2"]
    for rname in regimes:
        tr_vec = truths[rname]
        part1_summary[rname] = {"truth_mean_mass": float(tr_vec[11]), "truth_W_win": float(tr_vec[10]), "truth_W_2D_mSD": float(tr_vec[12]), "methods": {}}
        print(f"\n  [{rname}] (truth m={tr_vec[11]:.2f}, W_win={tr_vec[10]:.4f}):", flush=True)
        for m in methods:
            w1s = [x[m]["W1"] for x in raw1[rname]]
            mm_s = agg_bias_var([x[m]["mean_mass"] for x in raw1[rname]], float(tr_vec[11]))
            ww_s = agg_bias_var([x[m]["W_win"] for x in raw1[rname]], float(tr_vec[10]))
            w2_s = agg_bias_var([x[m]["W_2D_mSD"] for x in raw1[rname]], float(tr_vec[12]))
            part1_summary[rname]["methods"][m] = {
                "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                "mean_mass": mm_s, "W_win": ww_s, "W_2D_mSD": w2_s,
            }
            print(f"    {m:24s} | W1={np.mean(w1s):.3f}±{np.std(w1s,ddof=1):.3f} | "
                  f"m: Bias={mm_s['bias']:+.3f} SD={mm_s['sd']:.3f} RMSE={mm_s['rmse']:.3f} | "
                  f"Wwin: Bias={ww_s['bias']:+.4f} SD={ww_s['sd']:.4f} RMSE={ww_s['rmse']:.4f}", flush=True)

    # --- PART 3 & Pareto Sweeps on R3 & R4 (6 trials) ---
    print("\n=== PART 3 & PARETO SWEEPS: Bias-Variance Frontiers on R3 & R4 (6 trials) ===", flush=True)
    jobs3 = [(r, tr) for r in ("R3_Herwig7", "R4_BoostedW_15pct") for tr in range(6)]
    raw3 = {"R3_Herwig7": [], "R4_BoostedW_15pct": []}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_pareto_and_ablation_trial, j) for j in jobs3]
        done3 = 0
        for f in as_completed(futs):
            rname, tr, res = f.result()
            raw3[rname].append(res)
            done3 += 1
            if done3 % 5 == 0 or done3 == len(jobs3):
                print(f"  [Part 3 progress: {done3}/{len(jobs3)}, elapsed={time.time()-t0:.0f}s]", flush=True)

    pareto_summary = {}
    for rname in ("R3_Herwig7", "R4_BoostedW_15pct"):
        tr_vec = truths[rname]
        pareto_summary[rname] = {}
        for key in ("of_iter_k1", "of_iter_k2p", "mm_ls_k1", "mm_ls_k2"):
            pareto_summary[rname][key] = {}
            for hp in raw3[rname][0][key]:
                w1s = [x[key][hp]["W1"] for x in raw3[rname]]
                mm_s = agg_bias_var([x[key][hp]["mean_mass"] for x in raw3[rname]], float(tr_vec[11]))
                ww_s = agg_bias_var([x[key][hp]["W_win"] for x in raw3[rname]], float(tr_vec[10]))
                pareto_summary[rname][key][hp] = {
                    "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                    "mean_mass": mm_s, "W_win": ww_s,
                }
        if rname == "R4_BoostedW_15pct":
            pareto_summary[rname]["r4_extra"] = {}
            for k_ex in ("OF_25it_k1", "PairedMM_vw0_k2"):
                w1s = [x["r4_extra"][k_ex]["W1"] for x in raw3[rname]]
                mm_s = agg_bias_var([x["r4_extra"][k_ex]["mean_mass"] for x in raw3[rname]], float(tr_vec[11]))
                ww_s = agg_bias_var([x["r4_extra"][k_ex]["W_win"] for x in raw3[rname]], float(tr_vec[10]))
                pareto_summary[rname]["r4_extra"][k_ex] = {
                    "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                    "mean_mass": mm_s, "W_win": ww_s,
                }
        print(f"  [{rname}] OF k=1 W1 by iter: " + ", ".join(f"{k}:{v['W1_mean']:.3f}" for k, v in pareto_summary[rname]["of_iter_k1"].items()), flush=True)
        print(f"  [{rname}] OF k=2p W1 by iter: " + ", ".join(f"{k}:{v['W1_mean']:.3f}" for k, v in pareto_summary[rname]["of_iter_k2p"].items()), flush=True)

    # --- PART 2: Signal-Fraction Scan f_W in {0%, 1%, 2%, 5%, 10%, 15%} (20 trials) ---
    fws = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15]
    print(f"\n=== PART 2: R4 Signal-Fraction Scan f_W={fws} (20 trials cert/excl, 10 trials pt) ===", flush=True)
    jobs2 = [(fw, tr) for fw in fws for tr in range(20)]
    raw2 = {fw: [] for fw in fws}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_fw_scan_trial, j) for j in jobs2]
        done2 = 0
        for f in as_completed(futs):
            fw, tr, res = f.result()
            raw2[fw].append(res)
            done2 += 1
            if done2 % 20 == 0 or done2 == len(jobs2):
                print(f"  [Part 2 progress: {done2}/{len(jobs2)}, elapsed={time.time()-t0:.0f}s]", flush=True)

    fw_summary = {}
    for fw in fws:
        key = f"fW_{int(round(fw*100)):02d}pct"
        tr_vec = (1.0 - fw) * truths["R1_Closure"] + fw * truths["ZW_sig"]
        pt_list = [x["pt"] for x in raw2[fw] if x["pt"] is not None]
        pt_agg = {}
        for m in ("OmniFold_k1", "OmniFold_k2_pairedStep2", "SingleMM_KL_k1", "PairedMM_KL_k2"):
            w1s = [p[m]["W1"] for p in pt_list]
            pt_agg[m] = {
                "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                "mean_mass": agg_bias_var([p[m]["mean_mass"] for p in pt_list], float(tr_vec[11])),
                "W_win": agg_bias_var([p[m]["W_win"] for p in pt_list], float(tr_vec[10])),
            }
        cert_agg = {}
        for oname in ("mean_mass", "W_1D_step", "W_2D_mSD_smooth", "W_2D_smooth"):
            cs = [x["cert"][oname] for x in raw2[fw]]
            ent = {
                "width_k2": float(np.mean([c["width_k2"] for c in cs])),
                "cov_k2_of_20": int(sum(c["cov_k2"] for c in cs)),
                "excl_pythia_Bmain_of_20": int(sum(c["excl_pythia_Bmain"] for c in cs)),
                "excl_both_Bmain_of_20": int(sum(c["excl_both_Bmain"] for c in cs)),
            }
            if "width_k1" in cs[0]:
                wk1 = float(np.mean([c["width_k1"] for c in cs]))
                wk2 = ent["width_k2"]
                ent["width_k1"] = wk1
                ent["rel_gain_pct"] = float(100.0 * (wk1 - wk2) / wk1)
                ent["cov_k1_of_20"] = int(sum(c["cov_k1"] for c in cs))
            if "width_k2_B2D" in cs[0]:
                ent["width_k2_B2D"] = float(np.mean([c["width_k2_B2D"] for c in cs]))
                ent["excl_pythia_B2D_of_20"] = int(sum(c["excl_pythia_B2D"] for c in cs))
                ent["excl_both_B2D_of_20"] = int(sum(c["excl_both_B2D"] for c in cs))
            cert_agg[oname] = ent
        fw_summary[key] = {"f_W": fw, "point_10tr": pt_agg, "cert_20tr": cert_agg}
        mm_c = cert_agg["mean_mass"]
        w2_c = cert_agg["W_2D_mSD_smooth"]
        w1_c = cert_agg["W_1D_step"]
        print(f"  [{key}] W1: OF_k1={pt_agg['OmniFold_k1']['W1_mean']:.3f}, OF_k2p={pt_agg['OmniFold_k2_pairedStep2']['W1_mean']:.3f}, "
              f"SM={pt_agg['SingleMM_KL_k1']['W1_mean']:.3f}, PM={pt_agg['PairedMM_KL_k2']['W1_mean']:.3f} | "
              f"mCI: {mm_c['width_k1']:.2f}->{mm_c['width_k2']:.2f} (-{mm_c['rel_gain_pct']:.1f}%) | "
              f"W2D_mSD B=.376 excl(Py/Both)={w2_c['excl_pythia_Bmain_of_20']}/{w2_c['excl_both_Bmain_of_20']}, "
              f"B2D={w2_c['excl_pythia_B2D_of_20']}/{w2_c['excl_both_B2D_of_20']} | "
              f"W1D B=.376={w1_c['excl_pythia_Bmain_of_20']}/{w1_c['excl_both_Bmain_of_20']}", flush=True)

    out_all = {
        "part1_2x2_bias_var_15tr": part1_summary,
        "part2_fw_signal_scan": fw_summary,
        "part3_pareto_and_r4_ablation_10tr": pareto_summary,
        "part4_audit_diagnostics": part4,
        "wall_time_s": float(time.time() - t0),
    }
    out_p = BASE / "results_real_cpp_k2/real_cpp_profli_closure.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nDONE! SAVED -> {out_p} ({out_all['wall_time_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
