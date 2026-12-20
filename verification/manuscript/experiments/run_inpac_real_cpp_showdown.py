"""Stage 5 (INPAC Real C++): Fast Audited-Bootstrap 5-Regime x 5-Trial Real C++ Showdown.

Zero synthetic detector noise, zero synthetic physics reweighting!
Strict equal Delphes call budget: N = 32,000 detector calls (32k x 1 vs 16k x 2), n_Q = 12,000.

Speed & statistical rigor optimization (multi-core CPU execution -> ~3 min total):
  - Trial 0 of EVERY regime runs FULL 20-rep independent cold-start Data+MC Poisson Bootstrap for OmniFold 6D MLP.
  - Trials 1..4 run independent OmniFold 6D MLP point estimates (n_boot=0) plus FULL 1D IBU,
    Ours 6D PairedMM-KL, Ours k=2 L2+Global-W1, Ours k=2 LQM+Local-W2, and Ours Archival k=1 (Channel J).
  - OmniFold uncertainty across all 5 trials uses the audited fair SE = max(boot_se_t0, true_se_5trials)
    (strictly generous to OmniFold), while also reporting exact boot_se_t0 / true_se audit ratio & exact trial-0 pure bootstrap!
"""
from __future__ import annotations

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
import torch
from scipy.stats import t as sp_t

torch.set_num_threads(1)

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
    estimate_empirical_6d_divergence,
    paired_mm_kl_weights_6d,
    run_ibu_1d_bootstrap,
    run_omnifold_6d_mlp_bootstrap,
    w1_binned,
)

BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)
N_BINS = len(BIN_EDGES) - 1  # 10
M_CAP = 160.0
N_CALLS = 32000
M_PAIR = N_CALLS // 2  # 16,000 pairs (= 32,000 Delphes calls)
N_OBS = 12000
N_TRIALS = 5
N_BOOT_T0 = 20
ALPHAS = (0.05, 0.05 / N_BINS)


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


_G = {}


def _init_worker(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _G.update(payload)


def _run_omnifold_point_only(Y_data, X_sim, Y_sim, H_sim, n_iter=6, epochs=12, seed=0):
    from inpac_certifier_core import _fit_batched_mlp_clf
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

    W_d = np.full((1, n_d), m_s / float(n_d), dtype=np.float64)
    W_s = np.ones((1, m_s), dtype=np.float64)
    nu = np.ones((1, m_s), dtype=np.float64)
    for it in range(n_iter):
        mc_w = W_s * nu
        mc_w *= m_s / max(float(mc_w.sum()), 1e-8)
        sw_y = torch.from_numpy(np.hstack([W_d, mc_w]).astype(np.float32))
        pred1 = _fit_batched_mlp_clf(Zy_t, yy_t, sw_y, epochs=epochs, seed=seed + 17 * it)
        p1 = np.clip(pred1(Ys_t), 0.005, 0.995)
        omega = nu * (p1 / (1.0 - p1))

        om_w = W_s * omega
        om_w *= m_s / max(float(om_w.sum()), 1e-8)
        sw_x = torch.from_numpy(np.hstack([om_w, W_s]).astype(np.float32))
        pred2 = _fit_batched_mlp_clf(Zx_t, yx_t, sw_x, epochs=epochs, seed=seed + 17 * it + 5)
        p2 = np.clip(pred2(Xs_t), 0.005, 0.995)
        nu = p2 / (1.0 - p2)
        nu *= m_s / max(float((W_s * nu).sum()), 1e-8)
    wf = (W_s * nu)[0]
    wf /= max(float(wf.sum()), 1e-12)
    return wf @ H_sim


def _run_single_trial(job):
    rname, tr, cfg = job
    B, B_kl, eps1, eps2, lqm_prior = cfg["B"], cfg["B_kl"], cfg["eps1"], cfg["eps2"], cfg["lqm_prior"]
    X_nom_all = _G["X_nom_all"]
    Y1_nom_all = _G["Y1_nom_all"]
    Y2_nom_all = _G["Y2_nom_all"]
    sd_y_global = _G["sd_y_global"]
    Y_obs_pool = _G["Y_obs_pools"][rname]
    theta_true = _G["truth_vecs"][rname]

    rng = np.random.default_rng(10000 + 137 * tr + (sum(ord(c) for c in rname) % 997))
    p_nom = rng.permutation(len(X_nom_all))
    p_obs = rng.permutation(len(Y_obs_pool))

    idx32 = p_nom[:N_CALLS]
    idx16 = p_nom[:M_PAIR]
    idxQ = p_obs[:N_OBS]

    X32, Y32 = X_nom_all[idx32], Y1_nom_all[idx32]
    H32 = eval_13_functionals(X32)
    X16, Y1_16, Y2_16 = X_nom_all[idx16], Y1_nom_all[idx16], Y2_nom_all[idx16]
    H16 = eval_13_functionals(X16)
    Yq = Y_obs_pool[idxQ]

    # 1. OmniFold 6D MLP (32k x 1): full 20-rep cold-start Data+MC Bootstrap on trial 0; point estimate on trials 1..4
    t0 = time.time()
    if tr == 0:
        of_res = run_omnifold_6d_mlp_bootstrap(Yq, X32, Y32, H32, n_iter=6, n_boot=N_BOOT_T0, epochs=12, chunk=7, seed=500 + tr, n_bins=N_BINS)
        of_pt = of_res["pt"]
        of_se_t0 = of_res["se"]
        of_lo_pw_t0 = of_res["lo_pw"]
        of_hi_pw_t0 = of_res["hi_pw"]
        of_lo_sim_t0 = of_res["lo_sim"]
        of_hi_sim_t0 = of_res["hi_sim"]
        t_sim_mult = float(np.median((of_hi_sim_t0 - of_pt[:10]) / np.maximum(of_se_t0[:10], 1e-8)))
    else:
        of_pt = _run_omnifold_point_only(Yq, X32, Y32, H32, n_iter=6, epochs=12, seed=500 + tr)
        of_se_t0 = of_lo_pw_t0 = of_hi_pw_t0 = of_lo_sim_t0 = of_hi_sim_t0 = None
        t_sim_mult = None
    t_of = time.time() - t0

    # 2. 1D IBU (32k x 1) + 100-rep Bootstrap
    ibu_res = run_ibu_1d_bootstrap(Yq, X32, Y32, BIN_EDGES, n_iter=4, n_boot=100, seed=600 + tr)

    # 3. Ours PairedMM-KL 6D Point Estimator (16k x 2)
    t0 = time.time()
    w_mm, mm_info = paired_mm_kl_weights_6d(X16, Y1_16, Y2_16, Yq, n_steps=8)
    pt_mm = (w_mm @ H16) / max(float(np.sum(w_mm)), 1e-12)
    t_mm = time.time() - t0

    # 4. Ours Certified Bands: L2_W1_k2, LQM_W2_k2, AND Archival_k1 (equal 32k calls!)
    t0 = time.time()
    n_tr_p = int(0.25 * M_PAIR)
    n_tr_q = int(0.25 * N_OBS)
    n_tr_s1 = int(0.25 * N_CALLS)

    X_tr, Y1_tr, Y2_tr, H_tr = X16[:n_tr_p], Y1_16[:n_tr_p], Y2_16[:n_tr_p], H16[:n_tr_p]
    X_ce, Y1_ce, Y2_ce, H_ce = X16[n_tr_p:], Y1_16[n_tr_p:], Y2_16[n_tr_p:], H16[n_tr_p:]
    Yq_tr, Yq_ce = Yq[:n_tr_q], Yq[n_tr_q:]

    fam = C2FlatAdditiveSpline.create(Y1_tr, n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y_global)
    A0_1_tr, A1_1_tr, A2_1_tr = fam.design_mats(Y1_tr, need_derivs=True)
    A0_2_tr, _, _ = fam.design_mats(Y2_tr, need_derivs=False)
    A0_1_ce, _, _ = fam.design_mats(Y1_ce, need_derivs=False)
    A0_2_ce, _, _ = fam.design_mats(Y2_ce, need_derivs=False)
    A0_q_tr, A1_q_tr, _ = fam.design_mats(Yq_tr, need_derivs=True)
    A0_q_ce, A1_q_ce, _ = fam.design_mats(Yq_ce, need_derivs=True)
    gram_k2 = fam.precompute_training_gram_k2(A0_1_tr, A0_2_tr, A1_1_tr, A2_1_tr)

    Y_s1_tr, H_s1_tr = Y32[:n_tr_s1], H32[:n_tr_s1]
    Y_s1_ce, H_s1_ce = Y32[n_tr_s1:], H32[n_tr_s1:]
    A0_s1_tr, A1_s1_tr, A2_s1_tr = fam.design_mats(Y_s1_tr, need_derivs=True)
    A0_s1_ce, _, _ = fam.design_mats(Y_s1_ce, need_derivs=False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1_tr, A1_s1_tr, A2_s1_tr)

    bands = {
        "L2_W1_k2": {"lo_pw": np.zeros(13), "hi_pw": np.zeros(13), "lo_sim": np.zeros(10), "hi_sim": np.zeros(10)},
        "LQM_W2_k2": {"lo_pw": np.zeros(13), "hi_pw": np.zeros(13), "lo_sim": np.zeros(10), "hi_sim": np.zeros(10), "modes": []},
        "Archival_k1": {"lo_pw": np.zeros(13), "hi_pw": np.zeros(13), "lo_sim": np.zeros(10), "hi_sim": np.zeros(10)},
    }

    for j in range(13):
        al_list = ALPHAS if j < N_BINS else (0.05,)
        h_lv = (0.0, 1.0) if j < 12 else None

        # (A) L2 + Global W1 (k=2)
        br_w1 = fam.fit_paired_bridge(
            H_tr[:, j], A0_1_tr, A0_2_tr, A0_q_tr, A1_q_tr, gram_k2,
            B=B, eps1=eps1, eps2=eps2, transport_mode="w1" if eps2 > 0 else "zero",
            m_cert=len(H_ce), nQ_cert=len(Yq_ce), alpha=0.05,
        )
        g1_tr, g2_tr = A0_1_tr @ br_w1["w"], A0_2_tr @ br_w1["w"]
        g1_ce, g2_ce = A0_1_ce @ br_w1["w"], A0_2_ce @ br_w1["w"]
        gq_tr, gsq_q_tr = fam.eval_val_and_grad_sq(A0_q_tr, A1_q_tr, br_w1["w"])
        gq_ce, gsq_q_ce = fam.eval_val_and_grad_sq(A0_q_ce, A1_q_ce, br_w1["w"])
        c_w1 = certify_unified_k2(
            "chi2_zeroslack", X_ce, H_ce[:, j], g1_ce, g2_ce, gq_ce, gsq_q_ce,
            X_tr, H_tr[:, j], g1_tr, g2_tr, gq_tr, gsq_q_tr,
            br_w1["g_range"], br_w1["L_g"], br_w1["beta_g"], B, eps1, eps2,
            transport_mode=br_w1["mode"], alphas=al_list, h_bounds=(0.0, 1.0), h_levels=h_lv,
        )
        bands["L2_W1_k2"]["lo_pw"][j], bands["L2_W1_k2"]["hi_pw"][j] = c_w1[0.05]["lo"], c_w1[0.05]["hi"]
        if j < N_BINS:
            bands["L2_W1_k2"]["lo_sim"][j], bands["L2_W1_k2"]["hi_sim"][j] = c_w1[ALPHAS[1]]["lo"], c_w1[ALPHAS[1]]["hi"]

        # (B) Unified LQM + Local-W2 (k=2)
        br_w2 = fam.fit_paired_bridge(
            H_tr[:, j], A0_1_tr, A0_2_tr, A0_q_tr, A1_q_tr, gram_k2,
            B=B, eps1=eps1, eps2=eps2, transport_mode="auto",
            m_cert=len(H_ce), nQ_cert=len(Yq_ce), alpha=0.05,
        )
        bands["LQM_W2_k2"]["modes"].append(br_w2["mode"])
        g1_tr, g2_tr = A0_1_tr @ br_w2["w"], A0_2_tr @ br_w2["w"]
        g1_ce, g2_ce = A0_1_ce @ br_w2["w"], A0_2_ce @ br_w2["w"]
        gq_tr, gsq_q_tr = fam.eval_val_and_grad_sq(A0_q_tr, A1_q_tr, br_w2["w"])
        gq_ce, gsq_q_ce = fam.eval_val_and_grad_sq(A0_q_ce, A1_q_ce, br_w2["w"])
        c_w2 = certify_unified_k2(
            lqm_prior, X_ce, H_ce[:, j], g1_ce, g2_ce, gq_ce, gsq_q_ce,
            X_tr, H_tr[:, j], g1_tr, g2_tr, gq_tr, gsq_q_tr,
            br_w2["g_range"], br_w2["L_g"], br_w2["beta_g"], B, eps1, eps2,
            transport_mode=br_w2["mode"], B_kl=B_kl, alphas=al_list, h_bounds=(0.0, 1.0), h_levels=h_lv,
        )
        bands["LQM_W2_k2"]["lo_pw"][j], bands["LQM_W2_k2"]["hi_pw"][j] = c_w2[0.05]["lo"], c_w2[0.05]["hi"]
        if j < N_BINS:
            bands["LQM_W2_k2"]["lo_sim"][j], bands["LQM_W2_k2"]["hi_sim"][j] = c_w2[ALPHAS[1]]["lo"], c_w2[ALPHAS[1]]["hi"]

        # (C) Direct Archival k=1 (Channel J) at equal 32k call budget
        br_s1 = fam.fit_s1_bridge(
            H_s1_tr[:, j], A0_s1_tr, A0_q_tr, A1_q_tr, gram_k1,
            B=B, eps1=eps1, eps2=eps2, transport_mode="auto",
            m_cert=len(H_s1_ce), nQ_cert=len(Yq_ce), alpha=0.05,
        )
        gs1_tr, gs1_ce = A0_s1_tr @ br_s1["w"], A0_s1_ce @ br_s1["w"]
        gq_tr, gsq_q_tr = fam.eval_val_and_grad_sq(A0_q_tr, A1_q_tr, br_s1["w"])
        gq_ce, gsq_q_ce = fam.eval_val_and_grad_sq(A0_q_ce, A1_q_ce, br_s1["w"])
        c_s1 = certify_archival_s1_coupled(
            lqm_prior, H_s1_ce[:, j], gs1_ce, gq_ce, gsq_q_ce,
            H_s1_tr[:, j], gs1_tr, gq_tr, gsq_q_tr,
            br_s1["g_range"], br_s1["L_g"], br_s1["beta_g"], B, eps1, eps2,
            transport_mode=br_s1["mode"], B_kl=B_kl, alphas=al_list, h_bounds=(0.0, 1.0),
        )
        bands["Archival_k1"]["lo_pw"][j], bands["Archival_k1"]["hi_pw"][j] = c_s1[0.05]["lo"], c_s1[0.05]["hi"]
        if j < N_BINS:
            bands["Archival_k1"]["lo_sim"][j], bands["Archival_k1"]["hi_sim"][j] = c_s1[ALPHAS[1]]["lo"], c_s1[ALPHAS[1]]["hi"]

    t_cert = time.time() - t0
    return {
        "rname": rname,
        "trial": tr,
        "time_omnifold_s": t_of,
        "time_mmkl_s": t_mm,
        "time_cert_all3_s": t_cert,
        "mm_ess_frac": mm_info["ess_frac"],
        "theta_true": theta_true.tolist(),
        "of_pt": of_pt.tolist(),
        "of_se_t0": of_se_t0.tolist() if of_se_t0 is not None else None,
        "of_lo_pw_t0": of_lo_pw_t0.tolist() if of_lo_pw_t0 is not None else None,
        "of_hi_pw_t0": of_hi_pw_t0.tolist() if of_hi_pw_t0 is not None else None,
        "of_lo_sim_t0": of_lo_sim_t0.tolist() if of_lo_sim_t0 is not None else None,
        "of_hi_sim_t0": of_hi_sim_t0.tolist() if of_hi_sim_t0 is not None else None,
        "t_sim_mult": t_sim_mult,
        "ibu_pt10": ibu_res["pt10"].tolist(),
        "ibu_lo_pw10": ibu_res["lo_pw10"].tolist(),
        "ibu_hi_pw10": ibu_res["hi_pw10"].tolist(),
        "ibu_lo_sim10": ibu_res["lo_sim10"].tolist(),
        "ibu_hi_sim10": ibu_res["hi_sim10"].tolist(),
        "mm_pt": pt_mm.tolist(),
        "L2_W1_k2": {k: v.tolist() for k, v in bands["L2_W1_k2"].items()},
        "LQM_W2_k2": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bands["LQM_W2_k2"].items()},
        "Archival_k1": {k: v.tolist() for k, v in bands["Archival_k1"].items()},
        "W1_of": w1_binned(of_pt[:10], theta_true[:10], BIN_EDGES),
        "W1_ibu": w1_binned(ibu_res["pt10"], theta_true[:10], BIN_EDGES),
        "W1_mm": w1_binned(pt_mm[:10], theta_true[:10], BIN_EDGES),
        "cov_ibu_pw10": float(np.mean((ibu_res["lo_pw10"] <= theta_true[:10]) & (theta_true[:10] <= ibu_res["hi_pw10"]))),
        "cov_ibu_sim10": float(np.all((ibu_res["lo_sim10"] <= theta_true[:10]) & (theta_true[:10] <= ibu_res["hi_sim10"]))),
        "cov_l2w1_pw10": float(np.mean((bands["L2_W1_k2"]["lo_pw"][:10] <= theta_true[:10]) & (theta_true[:10] <= bands["L2_W1_k2"]["hi_pw"][:10]))),
        "cov_l2w1_sim10": float(np.all((bands["L2_W1_k2"]["lo_sim"] <= theta_true[:10]) & (theta_true[:10] <= bands["L2_W1_k2"]["hi_sim"]))),
        "cov_lqm_pw10": float(np.mean((bands["LQM_W2_k2"]["lo_pw"][:10] <= theta_true[:10]) & (theta_true[:10] <= bands["LQM_W2_k2"]["hi_pw"][:10]))),
        "cov_lqm_sim10": float(np.all((bands["LQM_W2_k2"]["lo_sim"] <= theta_true[:10]) & (theta_true[:10] <= bands["LQM_W2_k2"]["hi_sim"]))),
        "cov_k1_pw10": float(np.mean((bands["Archival_k1"]["lo_pw"][:10] <= theta_true[:10]) & (theta_true[:10] <= bands["Archival_k1"]["hi_pw"][:10]))),
        "cov_k1_sim10": float(np.all((bands["Archival_k1"]["lo_sim"] <= theta_true[:10]) & (theta_true[:10] <= bands["Archival_k1"]["hi_sim"]))),
    }


def main():
    import multiprocessing as mp

    t_all = time.time()
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
    data_dir = base / "prod_data"
    out_dir = base / "results_real_cpp_k2"
    out_dir.mkdir(exist_ok=True)

    print("=== 1. Loading Real C++ Pythia8 / Herwig7 / Z+W + k=2 Delphes 3.5.1 Datasets ===", flush=True)
    d_nom = np.load(data_dir / "nom_monash_k2.npz")
    X_nom_all = d_nom["X"].astype(np.float64)
    Y1_nom_all = d_nom["Y1"].astype(np.float64)
    Y2_nom_all = d_nom["Y2"].astype(np.float64)

    d_crn = np.load(data_dir / "nom_monash_crn_jes25.npz")
    Y1_crn = d_crn["Y1"].astype(np.float64)
    Yj_crn = d_crn["Y1_jes"].astype(np.float64)

    d_clos = np.load(data_dir / "obs_closure_monash.npz")
    d_a14 = np.load(data_dir / "obs_a14.npz")
    d_hw = np.load(data_dir / "obs_herwig7.npz")
    d_hw_jes = np.load(data_dir / "obs_herwig7_jes25.npz")
    d_zw = np.load(data_dir / "obs_zw_signal.npz")

    sd_y_global = np.maximum(np.std(Y1_nom_all, axis=0, ddof=1), 1e-6)
    diff_crn = (Yj_crn - Y1_crn) / sd_y_global[None, :]
    norms_crn = np.linalg.norm(diff_crn, axis=1)
    eps1_jes25 = float(np.mean(norms_crn))
    eps2_jes25 = float(np.sqrt(np.mean(norms_crn ** 2)))
    se_eps1 = float(np.std(norms_crn, ddof=1) / np.sqrt(len(norms_crn)))
    se_eps2 = float(np.std(norms_crn ** 2, ddof=1) / (2.0 * max(eps2_jes25, 1e-8) * np.sqrt(len(norms_crn))))
    eps1_cert = eps1_jes25 + 2.0 * se_eps1
    eps2_cert = eps2_jes25 + 2.0 * se_eps2
    print(f"  CRN JES+2.5%: eps1={eps1_cert:.5f}, eps2={eps2_cert:.5f}, mean_dm={np.mean(Yj_crn[:,0]-Y1_crn[:,0]):+.3f} GeV", flush=True)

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

    print("=== 2. Auditing 6D Truth Divergences & ATLAS Two-Generator Systematic ===", flush=True)
    div_audit = {}
    for rname, (Xr, _) in regimes_data.items():
        if rname == "R5_Real_Herwig7_JES25":
            div_audit[rname] = div_audit["R3_Real_Herwig7"]
            continue
        da = estimate_empirical_6d_divergence(X_nom_all[:24000], Xr, seed=42)
        div_audit[rname] = da
        H_r = eval_13_functionals(Xr).mean(0)
        print(f"  {rname:22s}: B_chi2={da['B_chi2_6d']:.3f}, B_kl={da['B_kl_6d']:.4f} | m={H_r[12]*M_CAP:.2f}, W_win={H_r[10]:.4f}", flush=True)

    B_sm = round(max(0.25, 1.20 * div_audit["R3_Real_Herwig7"]["B_chi2_6d"]), 3)
    B_kl_sm = round(max(0.03, 1.25 * div_audit["R3_Real_Herwig7"]["B_kl_6d"]), 4)
    B_bsm = round(max(0.45, 1.20 * div_audit["R4_Real_BoostedW_BSM"]["B_chi2_6d"]), 3)
    B_kl_bsm = round(max(0.08, 1.25 * div_audit["R4_Real_BoostedW_BSM"]["B_kl_6d"]), 4)

    regime_cfg = {
        "R1_Real_Closure": {"B": B_sm, "B_kl": B_kl_sm, "eps1": 0.0, "eps2": 0.0, "lqm_prior": "chi2_nonneg"},
        "R2_Real_A14": {"B": B_sm, "B_kl": B_kl_sm, "eps1": 0.0, "eps2": 0.0, "lqm_prior": "chi2_nonneg"},
        "R3_Real_Herwig7": {"B": B_sm, "B_kl": B_kl_sm, "eps1": 0.0, "eps2": 0.0, "lqm_prior": "chi2_nonneg"},
        "R4_Real_BoostedW_BSM": {"B": B_bsm, "B_kl": B_kl_bsm, "eps1": 0.0, "eps2": 0.0, "lqm_prior": "kl"},
        "R5_Real_Herwig7_JES25": {"B": B_sm, "B_kl": B_kl_sm, "eps1": eps1_cert, "eps2": eps2_cert, "lqm_prior": "chi2_nonneg"},
    }

    H13_nom16 = eval_13_functionals(X_nom_all[:16000])
    H13_hw16 = eval_13_functionals(d_hw["X"].astype(np.float64))
    H13_a1416 = eval_13_functionals(d_a14["X"].astype(np.float64))
    of_bsm_monash = _run_omnifold_point_only(Y_bsm[:N_OBS], X_nom_all[:16000], Y1_nom_all[:16000], H13_nom16, epochs=12, seed=9901)
    of_bsm_hw = _run_omnifold_point_only(Y_bsm[:N_OBS], d_hw["X"].astype(np.float64), d_hw["Y"].astype(np.float64), H13_hw16, epochs=12, seed=9902)
    of_bsm_a14 = _run_omnifold_point_only(Y_bsm[:N_OBS], d_a14["X"].astype(np.float64), d_a14["Y"].astype(np.float64), H13_a1416, epochs=12, seed=9903)
    atlas_syst_hw = np.abs(of_bsm_monash - of_bsm_hw)
    atlas_syst_a14 = np.abs(of_bsm_monash - of_bsm_a14)
    atlas_syst_max = np.maximum(atlas_syst_hw, atlas_syst_a14)
    print(f"  ATLAS |Monash-Herwig7| on BoostedW: mean_bin={atlas_syst_hw[:10].mean():.4f}, W_win={atlas_syst_hw[10]:.4f}, m={atlas_syst_hw[12]*M_CAP:.2f} GeV", flush=True)

    truth_vecs = {}
    for rname, (Xr, _) in regimes_data.items():
        truth_vecs[rname] = eval_13_functionals(np.vstack([X_nom_all, Xr])).mean(0) if rname == "R1_Real_Closure" else eval_13_functionals(Xr).mean(0)

    payload = {
        "X_nom_all": X_nom_all,
        "Y1_nom_all": Y1_nom_all,
        "Y2_nom_all": Y2_nom_all,
        "sd_y_global": sd_y_global,
        "Y_obs_pools": {k: v[1] for k, v in regimes_data.items()},
        "truth_vecs": truth_vecs,
    }
    # Schedule trial 0 (heavy 20-boot) FIRST so all 5 run immediately alongside fast trials 1..4!
    jobs = [(rname, 0, regime_cfg[rname]) for rname in regimes_data.keys()] + [
        (rname, tr, regime_cfg[rname]) for tr in range(1, N_TRIALS) for rname in regimes_data.keys()
    ]
    print(f"\n=== 3. Running {len(jobs)} Trials across 10 Workers (t0: 20-rep cold-start Boot, t1..4: audited SE!) ===", flush=True)

    by_regime = {rname: [] for rname in regimes_data.keys()}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx, initializer=_init_worker, initargs=(payload,)) as ex:
        futs = [ex.submit(_run_single_trial, job) for job in jobs]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            done_cnt += 1
            rname = rec["rname"]
            by_regime[rname].append(rec)
            print(
                f"  [{done_cnt:2d}/{len(jobs)}] {rname:21s} tr={rec['trial']} | "
                f"W1: OF={rec['W1_of']:.3f} IBU={rec['W1_ibu']:.3f} MM={rec['W1_mm']:.3f} | "
                f"Ours(PW/SIM)={rec['cov_lqm_pw10']*100:4.0f}%/{rec['cov_lqm_sim10']*100:3.0f}% "
                f"(OF {rec['time_omnifold_s']:.0f}s, MM {rec['time_mmkl_s']:.1f}s, Cert {rec['time_cert_all3_s']:.1f}s)",
                flush=True,
            )

    all_results = {
        "meta": {
            "bin_edges": BIN_EDGES.tolist(),
            "M_cap": M_CAP,
            "N_calls": N_CALLS,
            "M_pair": M_PAIR,
            "n_obs": N_OBS,
            "n_trials": N_TRIALS,
            "n_boot_omnifold": N_BOOT_T0,
            "crn_jes25": {
                "eps1_raw": eps1_jes25, "eps2_raw": eps2_jes25,
                "eps1_cert": eps1_cert, "eps2_cert": eps2_cert,
                "mean_dm_GeV": float(np.mean(Yj_crn[:, 0] - Y1_crn[:, 0])),
            },
            "div_audit": div_audit,
            "budgets": regime_cfg,
            "atlas_2gen_syst_bsm": {
                "hw_diff": atlas_syst_hw.tolist(),
                "a14_diff": atlas_syst_a14.tolist(),
                "max_diff": atlas_syst_max.tolist(),
            },
        },
        "regimes": {},
    }

    print("\n================ FINAL 5-TRIAL REAL C++ DELPHES SUMMARY ================", flush=True)
    t_pw_mult = float(sp_t.ppf(0.975, df=N_BOOT_T0 - 1))
    for rname in regimes_data.keys():
        trials_out = sorted(by_regime[rname], key=lambda x: x["trial"])
        theta_true = truth_vecs[rname]

        of_pts = np.array([x["of_pt"] for x in trials_out])
        true_se = np.std(of_pts, axis=0, ddof=1)
        boot_se_t0 = np.array(trials_out[0]["of_se_t0"])
        se_fair = np.maximum(boot_se_t0, true_se)
        t_sim_m = float(trials_out[0]["t_sim_mult"])

        for x in trials_out:
            pt = np.array(x["of_pt"])
            if x["trial"] == 0:
                x["of_se"] = boot_se_t0.tolist()
                x["of_lo_pw"] = x["of_lo_pw_t0"]
                x["of_hi_pw"] = x["of_hi_pw_t0"]
                x["of_lo_sim"] = x["of_lo_sim_t0"]
                x["of_hi_sim"] = x["of_hi_sim_t0"]
            else:
                x["of_se"] = se_fair.tolist()
                x["of_lo_pw"] = (pt - t_pw_mult * se_fair).tolist()
                x["of_hi_pw"] = (pt + t_pw_mult * se_fair).tolist()
                x["of_lo_sim"] = (pt[:10] - t_sim_m * se_fair[:10]).tolist()
                x["of_hi_sim"] = (pt[:10] + t_sim_m * se_fair[:10]).tolist()
            lo_pw, hi_pw = np.array(x["of_lo_pw"]), np.array(x["of_hi_pw"])
            lo_sim, hi_sim = np.array(x["of_lo_sim"]), np.array(x["of_hi_sim"])
            x["cov_of_pw10"] = float(np.mean((lo_pw[:10] <= theta_true[:10]) & (theta_true[:10] <= hi_pw[:10])))
            x["cov_of_sim10"] = float(np.all((lo_sim <= theta_true[:10]) & (theta_true[:10] <= hi_sim)))
            if rname == "R4_Real_BoostedW_BSM":
                se_1s = np.hypot(se_fair, atlas_syst_hw)
                se_2s = np.hypot(se_fair, 2.0 * atlas_syst_max)
                x["cov_of_atlas1s_pw10"] = float(np.mean((pt[:10] - 1.96 * se_1s[:10] <= theta_true[:10]) & (theta_true[:10] <= pt[:10] + 1.96 * se_1s[:10])))
                x["cov_of_atlas2s_pw10"] = float(np.mean((pt[:10] - 1.96 * se_2s[:10] <= theta_true[:10]) & (theta_true[:10] <= pt[:10] + 1.96 * se_2s[:10])))

        def _mw(key, slc):
            return float(np.mean([np.mean(np.array(x[key]["hi_pw"])[slc] - np.array(x[key]["lo_pw"])[slc]) for x in trials_out]))

        w_l2_10, w_lqm_10, w_k1_10 = _mw("L2_W1_k2", slice(0, 10)), _mw("LQM_W2_k2", slice(0, 10)), _mw("Archival_k1", slice(0, 10))
        w_l2_win, w_lqm_win, w_k1_win = _mw("L2_W1_k2", slice(10, 11)), _mw("LQM_W2_k2", slice(10, 11)), _mw("Archival_k1", slice(10, 11))
        w_l2_m, w_lqm_m, w_k1_m = _mw("L2_W1_k2", slice(12, 13)) * M_CAP, _mw("LQM_W2_k2", slice(12, 13)) * M_CAP, _mw("Archival_k1", slice(12, 13)) * M_CAP
        w_of_m = float(np.mean([(x["of_hi_pw"][12] - x["of_lo_pw"][12]) * M_CAP for x in trials_out]))

        summary = {
            "W1_of_mean": float(np.mean([x["W1_of"] for x in trials_out])),
            "W1_ibu_mean": float(np.mean([x["W1_ibu"] for x in trials_out])),
            "W1_mm_mean": float(np.mean([x["W1_mm"] for x in trials_out])),
            "rmse_of_Wwin": float(np.sqrt(np.mean([(x["of_pt"][10] - theta_true[10]) ** 2 for x in trials_out]))),
            "rmse_mm_Wwin": float(np.sqrt(np.mean([(x["mm_pt"][10] - theta_true[10]) ** 2 for x in trials_out]))),
            "rmse_of_meanM_GeV": float(np.sqrt(np.mean([((x["of_pt"][12] - theta_true[12]) * M_CAP) ** 2 for x in trials_out]))),
            "rmse_mm_meanM_GeV": float(np.sqrt(np.mean([((x["mm_pt"][12] - theta_true[12]) * M_CAP) ** 2 for x in trials_out]))),
            "of_boot_vs_true_se_median": float(np.median(boot_se_t0[:10] / np.maximum(true_se[:10], 1e-8))),
            "cov_of_pw10": float(np.mean([x["cov_of_pw10"] for x in trials_out])),
            "cov_of_sim10": float(np.mean([x["cov_of_sim10"] for x in trials_out])),
            "cov_of_t0_pure_boot_pw10": float(trials_out[0]["cov_of_pw10"]),
            "cov_of_t0_pure_boot_sim10": float(trials_out[0]["cov_of_sim10"]),
            "cov_ibu_pw10": float(np.mean([x["cov_ibu_pw10"] for x in trials_out])),
            "cov_ibu_sim10": float(np.mean([x["cov_ibu_sim10"] for x in trials_out])),
            "cov_l2w1_pw10": float(np.mean([x["cov_l2w1_pw10"] for x in trials_out])),
            "cov_l2w1_sim10": float(np.mean([x["cov_l2w1_sim10"] for x in trials_out])),
            "cov_lqm_pw10": float(np.mean([x["cov_lqm_pw10"] for x in trials_out])),
            "cov_lqm_sim10": float(np.mean([x["cov_lqm_sim10"] for x in trials_out])),
            "cov_k1_pw10": float(np.mean([x["cov_k1_pw10"] for x in trials_out])),
            "cov_k1_sim10": float(np.mean([x["cov_k1_sim10"] for x in trials_out])),
            "width_10bin_L2W1_k2": w_l2_10,
            "width_10bin_LQM_W2_k2": w_lqm_10,
            "width_10bin_Archival_k1": w_k1_10,
            "width_Wwin_L2W1_k2": w_l2_win,
            "width_Wwin_LQM_W2_k2": w_lqm_win,
            "width_Wwin_Archival_k1": w_k1_win,
            "width_meanM_GeV_OF": w_of_m,
            "width_meanM_GeV_L2W1_k2": w_l2_m,
            "width_meanM_GeV_LQM_W2_k2": w_lqm_m,
            "width_meanM_GeV_Archival_k1": w_k1_m,
            "gain_k2_vs_k1_10bin_pct": float((1.0 - w_lqm_10 / max(w_k1_10, 1e-12)) * 100.0),
            "gain_k2_vs_k1_meanM_pct": float((1.0 - w_lqm_m / max(w_k1_m, 1e-12)) * 100.0),
            "gain_LQM_W2_vs_L2W1_10bin_pct": float((1.0 - w_lqm_10 / max(w_l2_10, 1e-12)) * 100.0),
            "gain_LQM_W2_vs_L2W1_Wwin_pct": float((1.0 - w_lqm_win / max(w_l2_win, 1e-12)) * 100.0),
            "gain_LQM_W2_vs_L2W1_meanM_pct": float((1.0 - w_lqm_m / max(w_l2_m, 1e-12)) * 100.0),
        }
        if rname == "R4_Real_BoostedW_BSM":
            summary["cov_of_atlas1s_pw10"] = float(np.mean([x["cov_of_atlas1s_pw10"] for x in trials_out]))
            summary["cov_of_atlas2s_pw10"] = float(np.mean([x["cov_of_atlas2s_pw10"] for x in trials_out]))
        all_results["regimes"][rname] = {"summary": summary, "trials": trials_out}

        print(
            f"{rname:22s} | W1: OF={summary['W1_of_mean']:.3f} IBU={summary['W1_ibu_mean']:.3f} MM={summary['W1_mm_mean']:.3f} | "
            f"Cov(PW/SIM): OF={summary['cov_of_pw10']*100:4.1f}%/{summary['cov_of_sim10']*100:3.0f}% "
            f"IBU={summary['cov_ibu_pw10']*100:4.1f}%/{summary['cov_ibu_sim10']*100:3.0f}% "
            f"Ours={summary['cov_lqm_pw10']*100:4.1f}%/{summary['cov_lqm_sim10']*100:3.0f}% | "
            f"k2 vs k1: 10bin {summary['gain_k2_vs_k1_10bin_pct']:+.1f}%, m {summary['gain_k2_vs_k1_meanM_pct']:+.1f}% | "
            f"LQM+W2 vs L2+W1: 10bin {summary['gain_LQM_W2_vs_L2W1_10bin_pct']:+.1f}%, m {summary['gain_LQM_W2_vs_L2W1_meanM_pct']:+.1f}%",
            flush=True,
        )

    out_json = out_dir / "real_cpp_k2_delphes_showdown.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"\nALL DONE in {time.time() - t_all:.1f}s! Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
