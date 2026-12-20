"""Stage 5 (P2 Closure — INPAC Real C++): Modern 6D Unbinned Unfolding Baselines.

Evaluates three authentic modern post-OmniFold 6D unbinned unfolding baselines on the
EXACT SAME 5 real C++ Pythia8 / Herwig7 / Z+W + Delphes 3.5.1 CMS regimes, exact same
N = 32,000 detector call budget (32k x 1), n_Q = 12,000 observed events, and exact same
5-trial splits & seeds as run_inpac_real_cpp_showdown.py:

  1. Ensemble-OF (it=3, M=5): ATLAS/CMS production standard regularized early-stop
     ensembled OmniFold (5 independent random-init 6D MLPs averaged at every step).
  2. CFM-Unfold (6D OT-CFM): Modern generative unfolding via Optimal-Transport
     Conditional Flow Matching (Huetsch et al., SciPost Phys. 2024; Lipman et al. 2023),
     learning conditional velocity field v_theta(x_t, t | y) and sampling via 20-step
     midpoint ODE integration.
  3. Iter-CFM (3-iter EM): Iterative prior-adaptive Conditional Flow Matching
     (Backes / Huetsch et al. 2024), alternating 6D truth classifier prior reweighting
     with importance-weighted CFM fine-tuning (3 total generative passes).

Uncertainty protocol (100% identical & fair to vanilla OmniFold benchmark):
  - Full 15-replicate independent cold-start Data+MC Poisson Bootstrap on Trial 0
    (parallelized across 10 workers for ~4 min total wall time).
  - Audited fair SE = max(boot_SE_t0, true_SE_5trials) across all 5 trials, reporting
    exact boot_SE / true_SE audit ratios, 95% PW10, 95% SIM10, W1, W-window RMSE,
    and mean_mass RMSE.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import t as sp_t

torch.set_num_threads(1)

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import _fit_batched_mlp_clf, w1_binned

BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)
N_BINS = len(BIN_EDGES) - 1  # 10
M_CAP = 160.0
N_CALLS = 32000
N_OBS = 12000
N_TRIALS = 5
N_BOOT_T0 = 15


def eval_13_functionals(X: np.ndarray) -> np.ndarray:
    mj = X[:, 0]
    H = np.zeros((len(X), N_BINS + 3), dtype=float)
    for b in range(N_BINS):
        if b < N_BINS - 1:
            H[:, b] = ((mj >= BIN_EDGES[b]) & (mj < BIN_EDGES[b + 1])).astype(float)
        else:
            H[:, b] = (mj >= BIN_EDGES[b]).astype(float)
    H[:, 10] = ((mj >= 68.0) & (mj <= 92.0)).astype(float)
    H[:, 11] = (mj >= 70.0).astype(float)
    H[:, 12] = np.clip(mj, 0.0, M_CAP) / M_CAP
    return H


# ============================================================================
# Baseline 1: ATLAS/CMS Production Standard — Ensemble Early-Stop OmniFold
# ============================================================================
def run_ensemble_earlystop_omnifold(
    Y_data: np.ndarray,
    X_sim: np.ndarray,
    Y_sim: np.ndarray,
    H_sim: np.ndarray,
    w_data: np.ndarray,
    w_sim: np.ndarray,
    n_iter: int = 3,
    n_ens: int = 5,
    epochs: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Regularized Early-Stop Ensembled OmniFold (n_iter=3, M=5 MLPs averaged per step)."""
    t0 = time.time()
    n_d, m_s = len(Y_data), len(Y_sim)
    mu_y, sd_y = Y_sim.mean(0), np.maximum(Y_sim.std(0), 1e-6)
    mu_x, sd_x = X_sim.mean(0), np.maximum(X_sim.std(0), 1e-6)
    Ys = ((Y_sim - mu_y) / sd_y).astype(np.float32)
    Yd = ((Y_data - mu_y) / sd_y).astype(np.float32)
    Xs = ((X_sim - mu_x) / sd_x).astype(np.float32)

    Zy_t = torch.from_numpy(np.vstack([Yd, Ys]))
    yy_t = torch.from_numpy(np.concatenate([np.ones(n_d, np.float32), np.zeros(m_s, np.float32)]))
    Ys_t = torch.from_numpy(Ys)
    Zx_t = torch.from_numpy(np.vstack([Xs, Xs]))
    yx_t = torch.from_numpy(np.concatenate([np.ones(m_s, np.float32), np.zeros(m_s, np.float32)]))
    Xs_t = torch.from_numpy(Xs)

    wd = w_data.astype(np.float64) * (m_s / max(float(w_data.sum()), 1e-8))
    ws = w_sim.astype(np.float64) * (m_s / max(float(w_sim.sum()), 1e-8))
    Wd_ens = np.tile(wd[None, :], (n_ens, 1))
    Ws_ens = np.tile(ws[None, :], (n_ens, 1))

    nu = np.ones(m_s, dtype=np.float64)
    for it in range(n_iter):
        mc_w = ws * nu
        mc_w *= m_s / max(float(mc_w.sum()), 1e-8)
        sw_y = torch.from_numpy(np.hstack([Wd_ens, np.tile(mc_w[None, :], (n_ens, 1))]).astype(np.float32))
        pred1 = _fit_batched_mlp_clf(Zy_t, yy_t, sw_y, epochs=epochs, seed=seed + 31 * it)
        p1_ens = np.clip(pred1(Ys_t), 0.005, 0.995)  # (n_ens, m_s)
        p1_bar = np.mean(p1_ens, axis=0)
        omega = nu * (p1_bar / (1.0 - p1_bar))

        om_w = ws * omega
        om_w *= m_s / max(float(om_w.sum()), 1e-8)
        sw_x = torch.from_numpy(np.hstack([np.tile(om_w[None, :], (n_ens, 1)), Ws_ens]).astype(np.float32))
        pred2 = _fit_batched_mlp_clf(Zx_t, yx_t, sw_x, epochs=epochs, seed=seed + 31 * it + 11)
        p2_ens = np.clip(pred2(Xs_t), 0.005, 0.995)
        p2_bar = np.mean(p2_ens, axis=0)
        nu = p2_bar / (1.0 - p2_bar)
        nu *= m_s / max(float((ws * nu).sum()), 1e-8)
        del pred1, pred2, sw_y, sw_x

    wf = ws * nu
    wf /= max(float(wf.sum()), 1e-12)
    return wf @ H_sim, time.time() - t0


# ============================================================================
# Baselines 2 & 3: 6D OT-CFM Generative Unfolding & 3-Iter EM Iter-CFM
# ============================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t * self.freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class VelocityMLP6D(nn.Module):
    """Residual SiLU MLP velocity field v_theta(x_t, t | y) for 6D OT-CFM unfolding."""

    def __init__(self, dim: int = 6, t_dim: int = 32, hidden: int = 160):
        super().__init__()
        self.t_emb = SinusoidalTimeEmb(t_dim)
        self.in_proj = nn.Linear(dim + dim + t_dim, hidden)
        self.b1_a = nn.Linear(hidden, hidden)
        self.b1_b = nn.Linear(hidden, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.b2_a = nn.Linear(hidden, hidden)
        self.b2_b = nn.Linear(hidden, hidden)
        self.n2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(torch.cat([x_t, y, self.t_emb(t)], dim=-1)))
        h = h + self.b1_b(F.silu(self.b1_a(self.n1(h))))
        h = h + self.b2_b(F.silu(self.b2_a(self.n2(h))))
        return self.out(F.silu(h))


def _train_cfm_model(
    model: VelocityMLP6D,
    Xs_t: torch.Tensor,
    Ys_t: torch.Tensor,
    w_t: torch.Tensor,
    epochs: int,
    lr: float,
    bs: int,
    seed: int,
) -> None:
    g = torch.Generator()
    g.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    n = len(Xs_t)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            x1 = Xs_t[idx]
            y = Ys_t[idx]
            wb = w_t[idx]
            m_b = len(idx)
            t = torch.rand((m_b, 1), generator=g)
            x0 = torch.randn(x1.shape, generator=g)
            xt = (1.0 - t) * x0 + t * x1
            target = x1 - x0
            pred = model(xt, t, y)
            loss_per = torch.mean((pred - target) ** 2, dim=-1)
            loss = torch.sum(wb * loss_per) / torch.clamp(torch.sum(wb), min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


@torch.no_grad()
def _sample_cfm_ode(
    model: VelocityMLP6D,
    Yd_t: torch.Tensor,
    n_steps: int = 20,
    seed: int = 0,
    batch_size: int = 4096,
) -> np.ndarray:
    """20-step midpoint (RK2) ODE integration from N(0, I_6) at t=0 to unfolded X at t=1."""
    model.eval()
    g = torch.Generator()
    g.manual_seed(seed)
    n = len(Yd_t)
    dt = 1.0 / n_steps
    outs = []
    for st in range(0, n, batch_size):
        yb = Yd_t[st : st + batch_size]
        mb = len(yb)
        x = torch.randn((mb, 6), generator=g)
        for k in range(n_steps):
            t0 = torch.full((mb, 1), k * dt)
            t_mid = torch.full((mb, 1), (k + 0.5) * dt)
            v1 = model(x, t0, yb)
            x_mid = x + 0.5 * dt * v1
            v2 = model(x_mid, t_mid, yb)
            x = x + dt * v2
        outs.append(x.numpy().astype(np.float64))
    return np.vstack(outs)


def run_cfm_and_itercfm(
    Y_data: np.ndarray,
    X_sim: np.ndarray,
    Y_sim: np.ndarray,
    w_data: np.ndarray,
    w_sim: np.ndarray,
    epochs_init: int = 50,
    epochs_ft: int = 18,
    n_outer_iters: int = 3,
    ode_steps: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Runs 6D OT-CFM (1-shot) and continues into 3-iter EM Iter-CFM (reusing init model)."""
    t0 = time.time()
    torch.manual_seed(seed)
    n_d, m_s = len(Y_data), len(X_sim)

    mu_x, sd_x = X_sim.mean(0), np.maximum(X_sim.std(0), 1e-6)
    mu_y, sd_y = Y_sim.mean(0), np.maximum(Y_sim.std(0), 1e-6)
    Xs = ((X_sim - mu_x) / sd_x).astype(np.float32)
    Ys = ((Y_sim - mu_y) / sd_y).astype(np.float32)
    Yd = ((Y_data - mu_y) / sd_y).astype(np.float32)

    Xs_t = torch.from_numpy(Xs)
    Ys_t = torch.from_numpy(Ys)
    Yd_t = torch.from_numpy(Yd)

    ws_base = w_sim.astype(np.float64) * (m_s / max(float(w_sim.sum()), 1e-8))
    wd_norm = w_data.astype(np.float64) / max(float(w_data.sum()), 1e-12)

    # Pass 0: Standard 1-shot 6D OT-CFM under nominal MC prior P_0
    model = VelocityMLP6D(dim=6, t_dim=32, hidden=160)
    _train_cfm_model(model, Xs_t, Ys_t, torch.from_numpy(ws_base.astype(np.float32)), epochs=epochs_init, lr=2.5e-3, bs=512, seed=seed + 1)
    Xhat_std = _sample_cfm_ode(model, Yd_t, n_steps=ode_steps, seed=seed + 101)
    Xhat_0 = Xhat_std * sd_x[None, :] + mu_x[None, :]
    pt_cfm_1shot = wd_norm @ eval_13_functionals(Xhat_0)
    t_cfm = time.time() - t0

    # Passes 1..(n_outer_iters-1): Iterative prior-adaptive CFM (Backes/Huetsch 2024)
    # Alternate: classifier reweight P_0 -> P_hat^(k) in 6D truth space, then fine-tune CFM
    t1 = time.time()
    w_prior = np.ones(m_s, dtype=np.float64)
    Xhat_cur_std = Xhat_std.astype(np.float32)
    wd_clf = w_data.astype(np.float64) * (m_s / max(float(w_data.sum()), 1e-8))

    for it in range(1, n_outer_iters):
        Zx_t = torch.from_numpy(np.vstack([Xhat_cur_std, Xs]))
        yx_t = torch.from_numpy(np.concatenate([np.ones(n_d, np.float32), np.zeros(m_s, np.float32)]))
        # 3-MLP ensemble truth classifier for smooth prior ratio w(X) = p_hat(X) / p_0(X)
        sw = torch.from_numpy(np.tile(np.concatenate([wd_clf, ws_base])[None, :], (3, 1)).astype(np.float32))
        clf = _fit_batched_mlp_clf(Zx_t, yx_t, sw, hidden=64, epochs=12, lr=3e-3, wd=3e-4, bs=2048, seed=seed + 200 + 37 * it)
        p_x = np.mean(np.clip(clf(Xs_t), 0.01, 0.99), axis=0)
        w_prior = np.clip(p_x / (1.0 - p_x), 0.02, 40.0)
        w_eff = ws_base * w_prior
        w_eff *= m_s / max(float(w_eff.sum()), 1e-8)
        del clf, sw, Zx_t

        _train_cfm_model(model, Xs_t, Ys_t, torch.from_numpy(w_eff.astype(np.float32)), epochs=epochs_ft, lr=1.2e-3, bs=512, seed=seed + 300 + 37 * it)
        Xhat_cur_std = _sample_cfm_ode(model, Yd_t, n_steps=ode_steps, seed=seed + 400 + 37 * it).astype(np.float32)

    Xhat_final = Xhat_cur_std.astype(np.float64) * sd_x[None, :] + mu_x[None, :]
    pt_itercfm = wd_norm @ eval_13_functionals(Xhat_final)
    t_itercfm = t_cfm + (time.time() - t1)

    del model
    gc.collect()
    return pt_cfm_1shot, pt_itercfm, t_cfm, t_itercfm


# ============================================================================
# Parallel Worker Engine
# ============================================================================
_G = {}


def _init_worker(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _G.update(payload)


def _run_job(job):
    """Runs either a main trial point estimate (boot_idx=-1) or a Trial-0 bootstrap rep (boot_idx>=0)."""
    rname, tr, boot_idx = job
    X_nom_all = _G["X_nom_all"]
    Y1_nom_all = _G["Y1_nom_all"]
    Y_obs_pool = _G["Y_obs_pools"][rname]

    # Exact same split RNG as run_inpac_real_cpp_showdown.py!
    rng = np.random.default_rng(10000 + 137 * tr + (sum(ord(c) for c in rname) % 997))
    p_nom = rng.permutation(len(X_nom_all))
    p_obs = rng.permutation(len(Y_obs_pool))

    idx32 = p_nom[:N_CALLS]
    idxQ = p_obs[:N_OBS]
    X32, Y32 = X_nom_all[idx32], Y1_nom_all[idx32]
    H32 = eval_13_functionals(X32)
    Yq = Y_obs_pool[idxQ]

    if boot_idx < 0:
        w_d = np.ones(N_OBS, dtype=np.float64)
        w_s = np.ones(N_CALLS, dtype=np.float64)
        run_seed = 7000 + 97 * tr + (sum(ord(c) for c in rname) % 503)
    else:
        rng_b = np.random.default_rng(88000 + 1009 * boot_idx + (sum(ord(c) for c in rname) % 503))
        w_d = rng_b.poisson(1.0, size=N_OBS).astype(np.float64)
        w_s = rng_b.poisson(1.0, size=N_CALLS).astype(np.float64)
        run_seed = 90000 + 131 * boot_idx + (sum(ord(c) for c in rname) % 503)

    pt_eof, t_eof = run_ensemble_earlystop_omnifold(Yq, X32, Y32, H32, w_d, w_s, n_iter=3, n_ens=5, epochs=12, seed=run_seed)
    pt_cfm, pt_icfm, t_cfm, t_icfm = run_cfm_and_itercfm(Yq, X32, Y32, w_d, w_s, epochs_init=50, epochs_ft=18, n_outer_iters=3, ode_steps=20, seed=run_seed + 5000)

    return {
        "rname": rname,
        "trial": tr,
        "boot_idx": boot_idx,
        "pt_eof": pt_eof.tolist(),
        "pt_cfm": pt_cfm.tolist(),
        "pt_icfm": pt_icfm.tolist(),
        "t_eof_s": float(t_eof),
        "t_cfm_s": float(t_cfm),
        "t_icfm_s": float(t_icfm),
    }


def _summarize_method(pts_5: np.ndarray, boots_t0: np.ndarray, theta_true: np.ndarray, times_s: list[float]) -> dict:
    """Identical audited-SE coverage & accuracy aggregation as run_inpac_real_cpp_showdown.py."""
    se_boot = np.std(boots_t0, axis=0, ddof=1)
    se_true = np.std(pts_5, axis=0, ddof=1)
    se_fair = np.maximum(se_boot, se_true)

    df_b = max(len(boots_t0) - 1, 1)
    t_pw = float(sp_t.ppf(0.975, df=df_b))
    z_all = np.abs(boots_t0[:, :N_BINS] - boots_t0[:, :N_BINS].mean(0)) / np.maximum(se_boot[:N_BINS], 1e-8)
    q_maxt = float(np.quantile(np.max(z_all, axis=1), 0.95))
    t_sim = max(q_maxt, float(sp_t.ppf(1.0 - 0.05 / (2.0 * N_BINS), df=df_b)))

    pw_covs, sim_covs, w1s = [], [], []
    m_covs, wwin_covs = [], []
    for t_i in range(len(pts_5)):
        p = pts_5[t_i]
        w1s.append(w1_binned(p[:N_BINS], theta_true[:N_BINS], BIN_EDGES))
        lo_pw = p[:N_BINS] - t_pw * se_fair[:N_BINS]
        hi_pw = p[:N_BINS] + t_pw * se_fair[:N_BINS]
        lo_sim = p[:N_BINS] - t_sim * se_fair[:N_BINS]
        hi_sim = p[:N_BINS] + t_sim * se_fair[:N_BINS]
        pw_covs.append(float(np.mean((lo_pw <= theta_true[:N_BINS]) & (theta_true[:N_BINS] <= hi_pw))))
        sim_covs.append(float(np.all((lo_sim <= theta_true[:N_BINS]) & (theta_true[:N_BINS] <= hi_sim))))
        m_covs.append(float(abs(p[12] - theta_true[12]) <= t_pw * se_fair[12]))
        wwin_covs.append(float(abs(p[10] - theta_true[10]) <= t_pw * se_fair[10]))

    # Trial-0 pure bootstrap coverage (without true_SE floor)
    lo_pw0 = pts_5[0, :N_BINS] - t_pw * se_boot[:N_BINS]
    hi_pw0 = pts_5[0, :N_BINS] + t_pw * se_boot[:N_BINS]
    lo_sim0 = pts_5[0, :N_BINS] - t_sim * se_boot[:N_BINS]
    hi_sim0 = pts_5[0, :N_BINS] + t_sim * se_boot[:N_BINS]

    ratio_se = float(np.median(se_boot[:N_BINS] / np.maximum(se_true[:N_BINS], 1e-8)))
    return {
        "W1_GeV": float(np.mean(w1s)),
        "W1_sd_GeV": float(np.std(w1s, ddof=1)),
        "W_win_rmse": float(np.sqrt(np.mean((pts_5[:, 10] - theta_true[10]) ** 2))),
        "W_win_bias": float(np.mean(pts_5[:, 10] - theta_true[10])),
        "mean_mass_rmse_GeV": float(np.sqrt(np.mean(((pts_5[:, 12] - theta_true[12]) * M_CAP) ** 2))),
        "mean_mass_bias_GeV": float(np.mean((pts_5[:, 12] - theta_true[12]) * M_CAP)),
        "mean_mass_width_GeV": float(2.0 * t_pw * se_fair[12] * M_CAP),
        "mean_mass_cov": float(np.mean(m_covs)),
        "W_win_cov": float(np.mean(wwin_covs)),
        "pw10_cov": float(np.mean(pw_covs)),
        "sim10_cov": float(np.mean(sim_covs)),
        "t0_pure_boot_pw10_cov": float(np.mean((lo_pw0 <= theta_true[:N_BINS]) & (theta_true[:N_BINS] <= hi_pw0))),
        "t0_pure_boot_sim10_cov": float(np.all((lo_sim0 <= theta_true[:N_BINS]) & (theta_true[:N_BINS] <= hi_sim0))),
        "boot_se_over_true_se_med": ratio_se,
        "mean_runtime_s": float(np.mean(times_s)),
        "pt_mean13": pts_5.mean(0).tolist(),
    }


def main():
    import multiprocessing as mp

    t_all = time.time()
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
    data_dir = base / "prod_data"
    out_dir = base / "results_real_cpp_k2"
    out_dir.mkdir(exist_ok=True)

    print("=== 1. Loading Real C++ Datasets (Exact Match to Main Showdown) ===", flush=True)
    d_nom = np.load(data_dir / "nom_monash_k2.npz")
    X_nom_all = d_nom["X"].astype(np.float64)
    Y1_nom_all = d_nom["Y1"].astype(np.float64)

    d_clos = np.load(data_dir / "obs_closure_monash.npz")
    d_a14 = np.load(data_dir / "obs_a14.npz")
    d_hw = np.load(data_dir / "obs_herwig7.npz")
    d_hw_jes = np.load(data_dir / "obs_herwig7_jes25.npz")
    d_zw = np.load(data_dir / "obs_zw_signal.npz")

    rng_mix = np.random.default_rng(20261216)
    n_zw_use = min(len(d_zw["X"]), 2400)
    n_bg_use = min(int(round(n_zw_use * 0.85 / 0.15)), len(d_clos["X"]))
    perm_bg = rng_mix.permutation(len(d_clos["X"]))[:n_bg_use]
    perm_zw = rng_mix.permutation(len(d_zw["X"]))[:n_zw_use]
    X_bsm = np.vstack([d_clos["X"][perm_bg], d_zw["X"][perm_zw]]).astype(np.float64)
    Y_bsm = np.vstack([d_clos["Y"][perm_bg], d_zw["Y"][perm_zw]]).astype(np.float64)
    perm_m = rng_mix.permutation(len(X_bsm))
    X_bsm, Y_bsm = X_bsm[perm_m], Y_bsm[perm_m]

    regimes_data = {
        "R1_Real_Closure": (d_clos["X"].astype(np.float64), d_clos["Y"].astype(np.float64)),
        "R2_Real_A14": (d_a14["X"].astype(np.float64), d_a14["Y"].astype(np.float64)),
        "R3_Real_Herwig7": (d_hw["X"].astype(np.float64), d_hw["Y"].astype(np.float64)),
        "R4_Real_BoostedW_BSM": (X_bsm, Y_bsm),
        "R5_Real_Herwig7_JES25": (d_hw_jes["X"].astype(np.float64), d_hw_jes["Y"].astype(np.float64)),
    }

    truth_vecs = {}
    for rname, (Xr, _) in regimes_data.items():
        truth_vecs[rname] = (
            eval_13_functionals(np.vstack([X_nom_all, Xr])).mean(0)
            if rname == "R1_Real_Closure"
            else eval_13_functionals(Xr).mean(0)
        )

    payload = {
        "X_nom_all": X_nom_all,
        "Y1_nom_all": Y1_nom_all,
        "Y_obs_pools": {k: v[1] for k, v in regimes_data.items()},
    }

    # Build 25 point-estimate jobs + 75 Trial-0 cold-start bootstrap jobs = 100 fine-grained jobs!
    jobs = [(rname, tr, -1) for tr in range(N_TRIALS) for rname in regimes_data.keys()]
    jobs += [(rname, 0, b) for b in range(N_BOOT_T0) for rname in regimes_data.keys()]
    print(f"=== 2. Dispatching {len(jobs)} Jobs (25 trials + 75 boot reps) across 10 Workers ===", flush=True)

    pts_store = {r: {m: [None] * N_TRIALS for m in ("eof", "cfm", "icfm")} for r in regimes_data}
    boot_store = {r: {m: [None] * N_BOOT_T0 for m in ("eof", "cfm", "icfm")} for r in regimes_data}
    time_store = {r: {m: [] for m in ("eof", "cfm", "icfm")} for r in regimes_data}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_job, job) for job in jobs]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            done_cnt += 1
            r = rec["rname"]
            if rec["boot_idx"] < 0:
                tr = rec["trial"]
                pts_store[r]["eof"][tr] = np.array(rec["pt_eof"])
                pts_store[r]["cfm"][tr] = np.array(rec["pt_cfm"])
                pts_store[r]["icfm"][tr] = np.array(rec["pt_icfm"])
                time_store[r]["eof"].append(rec["t_eof_s"])
                time_store[r]["cfm"].append(rec["t_cfm_s"])
                time_store[r]["icfm"].append(rec["t_icfm_s"])
                tv = truth_vecs[r]
                w1_e = w1_binned(pts_store[r]["eof"][tr][:10], tv[:10], BIN_EDGES)
                w1_c = w1_binned(pts_store[r]["cfm"][tr][:10], tv[:10], BIN_EDGES)
                w1_i = w1_binned(pts_store[r]["icfm"][tr][:10], tv[:10], BIN_EDGES)
                print(
                    f"  [{done_cnt:3d}/{len(jobs)}] TRIAL {r:21s} tr={tr} | "
                    f"W1: EnsOF={w1_e:.3f} CFM={w1_c:.3f} IterCFM={w1_i:.3f} GeV | "
                    f"dt=({rec['t_eof_s']:.1f}s, {rec['t_cfm_s']:.1f}s, {rec['t_icfm_s']:.1f}s)",
                    flush=True,
                )
            else:
                b = rec["boot_idx"]
                boot_store[r]["eof"][b] = np.array(rec["pt_eof"])
                boot_store[r]["cfm"][b] = np.array(rec["pt_cfm"])
                boot_store[r]["icfm"][b] = np.array(rec["pt_icfm"])
                if done_cnt % 15 == 0 or done_cnt == len(jobs):
                    print(f"  [{done_cnt:3d}/{len(jobs)}] Bootstrap progress (elapsed {time.time()-t_all:.0f}s)...", flush=True)

    summary = {
        "meta": {
            "N_calls": N_CALLS,
            "n_Q": N_OBS,
            "n_trials": N_TRIALS,
            "n_boot_t0": N_BOOT_T0,
            "baselines": {
                "Ensemble_OF_it3_M5": "ATLAS/CMS production standard: 3-iteration Early-Stop OmniFold with 5-MLP ensemble per step",
                "CFM_Unfold_6D": "Optimal-Transport Conditional Flow Matching (Huetsch et al. 2024; 4-layer ResMLP h=160, 50 ep, 20-step RK2 ODE)",
                "Iter_CFM_3it": "Iterative Prior-Adaptive CFM (3 outer EM passes: 3-MLP truth reweighting + 18-ep importance-weighted CFM fine-tuning)",
            },
            "wall_time_s": float(time.time() - t_all),
        },
        "regimes": {},
    }

    print("\n================ MODERN 6D UNFOLDING BASELINES SUMMARY (N = 32k x 1) ================", flush=True)
    for rname in regimes_data:
        tv = truth_vecs[rname]
        res_r = {
            "truth_mean_mass_GeV": float(tv[12] * M_CAP),
            "truth_W_win": float(tv[10]),
            "Ensemble_OF_it3_M5": _summarize_method(np.array(pts_store[rname]["eof"]), np.array(boot_store[rname]["eof"]), tv, time_store[rname]["eof"]),
            "CFM_Unfold_6D": _summarize_method(np.array(pts_store[rname]["cfm"]), np.array(boot_store[rname]["cfm"]), tv, time_store[rname]["cfm"]),
            "Iter_CFM_3it": _summarize_method(np.array(pts_store[rname]["icfm"]), np.array(boot_store[rname]["icfm"]), tv, time_store[rname]["icfm"]),
        }
        summary["regimes"][rname] = res_r
        e, c, ic = res_r["Ensemble_OF_it3_M5"], res_r["CFM_Unfold_6D"], res_r["Iter_CFM_3it"]
        print(
            f"{rname:22s} | "
            f"EnsOF: W1={e['W1_GeV']:.3f} Wwin={e['W_win_rmse']:.4f} PW/SIM={e['pw10_cov']*100:4.1f}%/{e['sim10_cov']*100:3.0f}% | "
            f"CFM: W1={c['W1_GeV']:.3f} Wwin={c['W_win_rmse']:.4f} PW/SIM={c['pw10_cov']*100:4.1f}%/{c['sim10_cov']*100:3.0f}% | "
            f"IterCFM: W1={ic['W1_GeV']:.3f} Wwin={ic['W_win_rmse']:.4f} PW/SIM={ic['pw10_cov']*100:4.1f}%/{ic['sim10_cov']*100:3.0f}%",
            flush=True,
        )

    out_path = out_dir / "real_cpp_modern_baselines.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_path} (total wall time: {time.time() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
