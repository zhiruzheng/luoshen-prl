import os, sys, time, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm as sp_norm

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
HDIR = BASE / "hllhc_pu"
PDIR = HDIR / "prod_data"
OUT = BASE / "results_real_cpp_k2" / "real_cpp_hllhc_phase2_puppi_benchmark.json"
for _p in (Path(__file__).resolve().parent.parent / "src", Path(__file__).resolve().parent, BASE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
)

MUS = [0, 60, 140, 200]

def flci_cv(ratio_b_se, alpha=0.05):
    """Exact Armstrong-Kolesar folded-normal critical value cv_alpha(b/se):
    P(|N(ratio, 1)| > cv) = alpha."""
    r = max(float(ratio_b_se), 0.0)
    if r < 1e-9:
        return float(sp_norm.ppf(1.0 - alpha / 2.0))
    f = lambda c: (1.0 - sp_norm.cdf(c - r)) + sp_norm.cdf(-c - r) - alpha
    lo = max(r, sp_norm.ppf(1.0 - alpha / 2.0))
    hi = r + sp_norm.ppf(1.0 - alpha / 2.0) + 2.0
    return float(brentq(f, lo, hi, xtol=1e-10))

def betting_ucb_mean_bounded(vals, u_max, delta, seed=2026):
    """Exact Waudby-Smith & Ramdas (2024) predictable betting supermartingale UCB
    for i.i.d. vals in [0, u_max]: P(E[vals] > UCB) <= delta for all finite n.

    Under H_0: E[Z] >= mu, for any predictable 0 <= lam_t <= 0.75 / (u_max - mu):
      K_n(mu) = prod_{t=1}^n (1 - lam_t * (Z_t - mu)) >= 0
    satisfies E[K_n(mu)] <= 1, hence P(K_n(mu) >= 1/delta) <= delta.
    """
    z_in = np.asarray(vals, dtype=np.float64)
    n = len(z_in)
    M = float(u_max)
    assert float(np.min(z_in)) >= -1e-12 and float(np.max(z_in)) <= M + 1e-12
    rng = np.random.default_rng(seed)
    z = np.clip(z_in[rng.permutation(n)], 0.0, M)

    csum = np.concatenate([[0.0], np.cumsum(z[:-1])])
    csum2 = np.concatenate([[0.0], np.cumsum((z[:-1]) ** 2)])
    idx = np.arange(n, dtype=np.float64)
    prior_n = 10.0
    prior_v = (0.15 * M) ** 2
    mean_prev = np.where(idx > 0, csum / np.maximum(idx, 1.0), 0.5 * M)
    ss_prev = np.maximum(0.0, csum2 - idx * (mean_prev ** 2))
    v_pred = (prior_n * prior_v + ss_prev) / (prior_n + idx)
    thresh = float(np.log(1.0 / delta))
    lam_raw = np.sqrt(2.0 * thresh / (n * np.maximum(v_pred, 1e-12)))

    def log_capital(mu: float) -> float:
        gap = max(M - mu, 1e-12)
        lam = np.minimum(lam_raw, 0.75 / gap)
        factors = 1.0 - lam * (z - mu)
        if np.any(factors <= 0.0):
            return -np.inf
        return float(np.sum(np.log(factors)))

    lo = float(np.mean(z))
    hi = M - 1e-9
    if log_capital(hi) < thresh:
        return float(M)
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if log_capital(mid) >= thresh:
            hi = mid
        else:
            lo = mid
    return float(hi)

def crn_transfer_betting(Y_nom, Y_jes, sd_y, B=0.376, D_max=1.00, delta_crn=0.005):
    """Theorem 3 + Corollary 3.1 exact non-asymptotic CRN P0->P transfer with
    predictable betting UCB on D in [0, D_max] and (D - c0)^2 in [0, v_max]."""
    diff = (Y_jes - Y_nom) / sd_y[None, :]
    D = np.sum(diff * diff, axis=1)
    eps2_p0 = float(np.sqrt(np.mean(D)))
    d_max_emp = float(np.max(D))
    d_mean_emp = float(np.mean(D))
    d_sd_emp = float(np.std(D, ddof=1))
    # Split 20% for centering c0, 80% for strict held-out betting UCB!
    n0 = len(D) // 5
    c0 = float(np.clip(np.mean(D[:n0]), 0.0, D_max))
    D_cert = np.clip(D[n0:], 0.0, D_max)
    mu_ucb = betting_ucb_mean_bounded(D_cert, D_max, delta_crn / 2.0, seed=2026)
    v_max = max(c0, D_max - c0) ** 2
    var_ucb = betting_ucb_mean_bounded((D_cert - c0) ** 2, v_max, delta_crn / 2.0, seed=2027)
    eps2_bet = float(np.sqrt(mu_ucb + B * np.sqrt(max(var_ucb, 0.0))))
    eps2_plugin_p = float(np.sqrt(d_mean_emp + B * d_sd_emp))
    return {
        "n_crn": int(len(D)),
        "eps2_P0_raw": eps2_p0,
        "eps2_P_plugin": eps2_plugin_p,
        "eps2_P_betting": eps2_bet,
        "mu_ucb": float(mu_ucb),
        "sd_ucb": float(np.sqrt(max(var_ucb, 0.0))),
        "D_mean": d_mean_emp,
        "D_sd": d_sd_emp,
        "D_max_emp": d_max_emp,
        "D_max_env": D_max,
        "frac_above_Dmax": float(np.mean(D > D_max)),
    }

def eval_obs(X, name):
    m, t21, msd = X[:, 0], X[:, 2], X[:, 3]
    if name == "mean_mass":
        return np.clip(m, 0.0, 160.0) / 160.0, 160.0, False
    if name == "mean_mSD":
        return np.clip(msd, 0.0, 160.0) / 160.0, 160.0, False
    if name == "W_1D_step":
        return ((m >= 68.0) & (m <= 92.0)).astype(float), 1.0, True
    if name == "W_1D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 76.0) / 14.0) ** 2), 1.0, False
    if name == "W_2D_smooth":
        return np.exp(-0.5 * ((m - 80.4) / 14.0) ** 2) / (1.0 + np.exp((t21 - 0.55) / 0.08)), 1.0, False
    if name == "W_2D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 76.0) / 14.0) ** 2) / (1.0 + np.exp((t21 - 0.55) / 0.08)), 1.0, False
    raise ValueError(name)

_DATA = {}
def _init_worker(mu):
    os.environ["OMP_NUM_THREADS"] = "1"
    dn = np.load(PDIR / f"phase2_puppi_mu{mu}_nom.npz")
    dt = np.load(PDIR / f"phase2_puppi_mu{mu}_targets.npz")
    # Pair pool (16k) + extra single pool (16k) -> full 32k single pool!
    ok_p = dn["pass1_pair"] & dn["pass2_pair"]
    ok_e = dn["pass1_extra"]
    Xp, Y1p, Y2p = dn["X_pair"][ok_p].astype(np.float64), dn["Y1_pair"][ok_p].astype(np.float64), dn["Y2_pair"][ok_p].astype(np.float64)
    Xe, Y1e = dn["X_extra"][ok_e].astype(np.float64), dn["Y1_extra"][ok_e].astype(np.float64)
    X32_all = np.vstack([Xp, Xe])
    Y32_all = np.vstack([Y1p, Y1e])
    sd_y = np.std(Y32_all, axis=0) + 1e-12

    ok_tp = dt["pass_py8"]
    ok_tj = dt["pass_py8_jes"]
    ok_tw = dt["pass_zw"]
    ok_th = dt["pass_hw7"]
    _DATA.clear()
    _DATA.update({
        "mu": mu, "sd_y": sd_y,
        "Xp": Xp, "Y1p": Y1p, "Y2p": Y2p,
        "X32": X32_all, "Y32": Y32_all,
        "X_py8": dt["X_py8"][ok_tp].astype(np.float64), "Y_py8": dt["Y_py8"][ok_tp].astype(np.float64),
        "X_py8_jes": dt["X_py8"][ok_tj].astype(np.float64), "Y_py8_jes": dt["Y_py8_jes"][ok_tj].astype(np.float64),
        "X_zw": dt["X_zw"][ok_tw].astype(np.float64), "Y_zw": dt["Y_zw"][ok_tw].astype(np.float64),
        "X_hw7": dt["X_hw7"][ok_th].astype(np.float64), "Y_hw7": dt["Y_hw7"][ok_th].astype(np.float64),
    })

def _run_trial(job):
    suite, obs_name, scen, tr, B_val, eps2_val, alpha_cert = job
    D = _DATA
    sd_y = D["sd_y"]
    seed = 70000 + 1000 * D["mu"] + 137 * tr + (sum(ord(c) for c in (suite + obs_name + scen)) % 997)
    rng = np.random.default_rng(seed)

    # Equal budget N = 32,000 detector calls (or exact available min(16000, len(Xp))*2 so k=2 and k=1 match to the exact call!)
    M_PAIR = min(16000, len(D["Xp"]), len(D["X32"]) // 2)
    N_CALLS = 2 * M_PAIR

    p_pair = rng.permutation(len(D["Xp"]))[:M_PAIR]
    p_sing = rng.permutation(len(D["X32"]))[:N_CALLS]
    X16, Y16_1, Y16_2 = D["Xp"][p_pair], D["Y1p"][p_pair], D["Y2p"][p_pair]
    X32, Y32 = D["X32"][p_sing], D["Y32"][p_sing]

    # Build target sample (n_Q = 6,000)
    N_OBS = 5600
    if scen == "R4":
        n_w = int(round(0.15 * N_OBS))
        n_p = N_OBS - n_w
        ip = rng.choice(len(D["X_py8"]), size=n_p, replace=False)
        iw = rng.choice(len(D["X_zw"]), size=n_w, replace=False)
        Xq = np.vstack([D["X_py8"][ip], D["X_zw"][iw]])
        Yq = np.vstack([D["Y_py8"][ip], D["Y_zw"][iw]])
        perm_q = rng.permutation(N_OBS)
        Xq, Yq = Xq[perm_q], Yq[perm_q]
    elif scen == "R1":
        ip = rng.choice(len(D["X_py8"]), size=min(N_OBS, len(D["X_py8"])), replace=False)
        Xq, Yq = D["X_py8"][ip], D["Y_py8"][ip]
    elif scen == "R3":
        ih = rng.choice(len(D["X_hw7"]), size=min(N_OBS, len(D["X_hw7"])), replace=False)
        Xq, Yq = D["X_hw7"][ih], D["Y_hw7"][ih]
    elif scen == "R5_JES":
        ij = rng.choice(len(D["X_py8_jes"]), size=min(N_OBS, len(D["X_py8_jes"])), replace=False)
        Xq, Yq = D["X_py8_jes"][ij], D["Y_py8_jes"][ij]
    else:
        raise ValueError(scen)

    h16, sc, _ = eval_obs(X16, obs_name)
    h32, _, _ = eval_obs(X32, obs_name)
    hq, _, _ = eval_obs(Xq, obs_name)
    th_true_sample = float(np.mean(hq)) * sc

    # Population truths on full target pools
    th_py8 = float(np.mean(eval_obs(D["X_py8"], obs_name)[0])) * sc
    th_hw7 = float(np.mean(eval_obs(D["X_hw7"], obs_name)[0])) * sc
    th_zw = float(np.mean(eval_obs(D["X_zw"], obs_name)[0])) * sc
    if scen == "R4": th_pop = 0.85 * th_py8 + 0.15 * th_zw
    elif scen in ("R1", "R5_JES"): th_pop = th_py8
    elif scen == "R3": th_pop = th_hw7

    n_tr_p, n_tr_s1, n_tr_q = M_PAIR // 4, N_CALLS // 4, len(Yq) // 4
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

    # 1) Luoshen k=2 (16k x 2)
    t_mode = "w2" if eps2_val > 0.0 else "auto"
    br2 = fam.fit_paired_bridge(h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                                B=B_val, eps1=0.0, eps2=eps2_val, transport_mode=t_mode,
                                m_cert=M_PAIR - n_tr_p, nQ_cert=len(Yq) - n_tr_q, alpha=alpha_cert)
    g1t, g2t = A0_1t @ br2["w"], A0_2t @ br2["w"]
    g1c, g2c = A0_1c @ br2["w"], A0_2c @ br2["w"]
    gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
    gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
    c2 = certify_unified_k2(
        "chi2_zeroslack", X16[n_tr_p:], h16[n_tr_p:], g1c, g2c, gqc, gsq_c,
        X16[:n_tr_p], h16[:n_tr_p], g1t, g2t, gqt, gsq_t,
        br2["g_range"], br2["L_g"], br2["beta_g"], B_val, 0.0, eps2_val,
        transport_mode=br2["mode"], alphas=(alpha_cert,), h_bounds=(0.0, 1.0),
    )[alpha_cert]
    lo2, hi2 = c2["lo"] * sc, c2["hi"] * sc

    # Exact unbiased rho = E[Var(g|X)] / E[r_g^2] on held-out pairs
    R1c, R2c = h16[n_tr_p:] - g1c, h16[n_tr_p:] - g2c
    e_rg2 = max(1e-10, float(np.mean(R1c * R2c)))
    e_varg = max(0.0, 0.5 * float(np.mean((g1c - g2c) ** 2)))
    sd_rg, sd_varg = float(np.sqrt(e_rg2)) * sc, float(np.sqrt(e_varg)) * sc
    rho = float(e_varg / e_rg2)
    w_res2 = 2.0 * B_val * sd_rg
    w_det2 = 2.0 * (eps2_val * float(np.sqrt(np.mean(gsq_c))) + 0.5 * br2["beta_g"] * eps2_val**2) * sc

    # 2) Archival Luoshen k=1 (32k x 1)
    br1 = fam.fit_s1_bridge(h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1,
                            B=B_val, eps1=0.0, eps2=eps2_val, transport_mode=t_mode,
                            m_cert=N_CALLS - n_tr_s1, nQ_cert=len(Yq) - n_tr_q, alpha=alpha_cert)
    gs1t, gs1c = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
    gqt1, gsq_t1 = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
    gqc1, gsq_c1 = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
    c1 = certify_archival_s1_coupled(
        "chi2_zeroslack", h32[n_tr_s1:], gs1c, gqc1, gsq_c1,
        h32[:n_tr_s1], gs1t, gqt1, gsq_t1,
        br1["g_range"], br1["L_g"], br1["beta_g"], B_val, 0.0, eps2_val,
        transport_mode=br1["mode"], alphas=(alpha_cert,), h_bounds=(0.0, 1.0),
    )[alpha_cert]
    lo1, hi1 = c1["lo"] * sc, c1["hi"] * sc
    r_c1 = h32[n_tr_s1:] - gs1c
    sd_R1 = float(np.sqrt(np.mean(r_c1**2))) * sc
    w_res1 = 2.0 * B_val * sd_R1
    w_det1 = 2.0 * (eps2_val * float(np.sqrt(np.mean(gsq_c1))) + 0.5 * br1["beta_g"] * eps2_val**2) * sc

    # 3) Matched-uncertainty-set FLCI (32k x 1, split AND optimistic no-split)
    est_sp = float(np.mean(gqc1) + np.mean(r_c1))
    se_sp = float(np.sqrt(np.var(gqc1, ddof=1) / len(gqc1) + np.var(r_c1, ddof=1) / len(r_c1)))
    det_bias_sp = eps2_val * float(np.sqrt(np.mean(gsq_c1))) + 0.5 * br1["beta_g"] * eps2_val**2
    b_sp = B_val * float(np.sqrt(np.mean(r_c1**2))) + det_bias_sp
    hw_sp = flci_cv(b_sp / max(se_sp, 1e-12), alpha=alpha_cert) * se_sp
    lo_fsp, hi_fsp = (est_sp - hw_sp) * sc, (est_sp + hw_sp) * sc

    # No-split FLCI (uses full 32k & full n_Q)
    g_all = np.concatenate([gs1t, gs1c])
    r_all = h32 - g_all
    gq_all = np.concatenate([gqt1, gqc1])
    gsq_all = np.concatenate([gsq_t1, gsq_c1])
    est_ns = float(np.mean(gq_all) + np.mean(r_all))
    se_ns = float(np.sqrt(np.var(gq_all, ddof=1) / len(gq_all) + np.var(r_all, ddof=1) / len(r_all)))
    det_bias_ns = eps2_val * float(np.sqrt(np.mean(gsq_all))) + 0.5 * br1["beta_g"] * eps2_val**2
    b_ns = B_val * float(np.sqrt(np.mean(r_all**2))) + det_bias_ns
    hw_ns = flci_cv(b_ns / max(se_ns, 1e-12), alpha=alpha_cert) * se_ns
    lo_fns, hi_fns = (est_ns - hw_ns) * sc, (est_ns + hw_ns) * sc

    def excl(lo, hi, target_v):
        return (lo > target_v) or (hi < target_v)

    return {
        "suite": suite, "obs": obs_name, "scen": scen, "tr": tr, "B": B_val, "eps2": eps2_val,
        "th_pop": th_pop, "th_py8": th_py8, "th_hw7": th_hw7,
        "sd_rg": sd_rg, "sd_varg": sd_varg, "rho": rho,
        "w_k1": hi1 - lo1, "w_k2": hi2 - lo2,
        "w_fl_sp": hi_fsp - lo_fsp, "w_fl_ns": hi_fns - lo_fns,
        "w_res1": w_res1, "w_res2": w_res2, "w_det1": w_det1, "w_det2": w_det2,
        "cov_k1": int(lo1 <= th_pop <= hi1),
        "cov_k2": int(lo2 <= th_pop <= hi2),
        "cov_fl_sp": int(lo_fsp <= th_pop <= hi_fsp),
        "cov_fl_ns": int(lo_fns <= th_pop <= hi_fns),
        "excl_py8_k1": int(excl(lo1, hi1, th_py8)),
        "excl_py8_k2": int(excl(lo2, hi2, th_py8)),
        "excl_py8_fl_sp": int(excl(lo_fsp, hi_fsp, th_py8)),
        "excl_py8_fl_ns": int(excl(lo_fns, hi_fns, th_py8)),
        "excl_both_k1": int(excl(lo1, hi1, th_py8) and excl(lo1, hi1, th_hw7)),
        "excl_both_k2": int(excl(lo2, hi2, th_py8) and excl(lo2, hi2, th_hw7)),
        "excl_both_fl_sp": int(excl(lo_fsp, hi_fsp, th_py8) and excl(lo_fsp, hi_fsp, th_hw7)),
        "excl_both_fl_ns": int(excl(lo_fns, hi_fns, th_py8) and excl(lo_fns, hi_fns, th_hw7)),
    }

def aggregate(rows):
    w1 = np.array([r["w_k1"] for r in rows])
    w2 = np.array([r["w_k2"] for r in rows])
    wf = np.array([r["w_fl_sp"] for r in rows])
    wn = np.array([r["w_fl_ns"] for r in rows])
    rho_m = float(np.mean([r["rho"] for r in rows]))
    th_gain = (1.0 - 1.0 / np.sqrt(1.0 + rho_m)) * 100.0
    return {
        "n_trials": len(rows),
        "B": rows[0]["B"], "eps2": rows[0]["eps2"],
        "th_pop": rows[0]["th_pop"], "th_py8": rows[0]["th_py8"], "th_hw7": rows[0]["th_hw7"],
        "sd_rg_mean": float(np.mean([r["sd_rg"] for r in rows])),
        "sd_varg_mean": float(np.mean([r["sd_varg"] for r in rows])),
        "rho_mean": rho_m,
        "theory_asymp_k2_gain_pct": th_gain,
        "w_k1_mean": float(np.mean(w1)), "w_k2_mean": float(np.mean(w2)),
        "w_fl_split_mean": float(np.mean(wf)), "w_fl_nosplit_mean": float(np.mean(wn)),
        "w_res1_mean": float(np.mean([r["w_res1"] for r in rows])),
        "w_res2_mean": float(np.mean([r["w_res2"] for r in rows])),
        "w_det2_mean": float(np.mean([r["w_det2"] for r in rows])),
        "gain_k2_vs_k1_pct": float((1.0 - np.mean(w2) / np.mean(w1)) * 100.0),
        "gain_k2_vs_fl_split_pct": float((1.0 - np.mean(w2) / np.mean(wf)) * 100.0),
        "gain_k2_vs_fl_nosplit_pct": float((1.0 - np.mean(w2) / np.mean(wn)) * 100.0),
        "wins_k2_vs_k1": int(np.sum(w2 < w1)),
        "wins_k2_vs_fl_split": int(np.sum(w2 < wf)),
        "wins_k2_vs_fl_nosplit": int(np.sum(w2 < wn)),
        "cov_k1": int(np.sum([r["cov_k1"] for r in rows])),
        "cov_k2": int(np.sum([r["cov_k2"] for r in rows])),
        "cov_fl_split": int(np.sum([r["cov_fl_sp"] for r in rows])),
        "cov_fl_nosplit": int(np.sum([r["cov_fl_ns"] for r in rows])),
        "excl_py8_k1": int(np.sum([r["excl_py8_k1"] for r in rows])),
        "excl_py8_k2": int(np.sum([r["excl_py8_k2"] for r in rows])),
        "excl_py8_fl_split": int(np.sum([r["excl_py8_fl_sp"] for r in rows])),
        "excl_py8_fl_nosplit": int(np.sum([r["excl_py8_fl_ns"] for r in rows])),
        "excl_both_k1": int(np.sum([r["excl_both_k1"] for r in rows])),
        "excl_both_k2": int(np.sum([r["excl_both_k2"] for r in rows])),
        "excl_both_fl_split": int(np.sum([r["excl_both_fl_sp"] for r in rows])),
        "excl_both_fl_nosplit": int(np.sum([r["excl_both_fl_ns"] for r in rows])),
    }

def main():
    t0 = time.time()
    prod_sum = json.loads((PDIR / "production_summary.json").read_text())
    results = {"production_summary": prod_sum, "crn_jes25_by_mu": {}, "by_mu": {}}

    obs_r4 = ["mean_mass", "mean_mSD", "W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth"]
    obs_null = ["mean_mass", "mean_mSD", "W_2D_smooth", "W_2D_mSD_smooth"]
    obs_jes = ["mean_mass", "mean_mSD"]

    for mu in MUS:
        t_mu = time.time()
        print(f"\n================ HL-LHC CMS PHASE-II PUPPI: <mu> = {mu} ================", flush=True)
        dn = np.load(PDIR / f"phase2_puppi_mu{mu}_nom.npz")
        ok_p = dn["pass1_pair"] & dn["pass2_pair"] & dn["passj_pair"]
        ok_e = dn["pass1_extra"]
        Y32_all = np.vstack([dn["Y1_pair"][ok_p].astype(np.float64), dn["Y1_extra"][ok_e].astype(np.float64)])
        sd_y = np.std(Y32_all, axis=0) + 1e-12

        # Exact CRN +2.5% JES calibration on all 16k pairs at this mu!
        crn_050 = crn_transfer_betting(dn["Y1_pair"][ok_p].astype(np.float64),
                                       dn["Y1_jes_pair"][ok_p].astype(np.float64),
                                       sd_y, B=0.376, D_max=0.50, delta_crn=0.005)
        crn_100 = crn_transfer_betting(dn["Y1_pair"][ok_p].astype(np.float64),
                                       dn["Y1_jes_pair"][ok_p].astype(np.float64),
                                       sd_y, B=0.376, D_max=1.00, delta_crn=0.005)
        results["crn_jes25_by_mu"][str(mu)] = {"Dmax_0.50": crn_050, "Dmax_1.00": crn_100}
        print(f"  [CRN +2.5% JES] raw eps2_P0={crn_050['eps2_P0_raw']:.4f}, plugin_P={crn_050['eps2_P_plugin']:.4f}, "
              f"bet(Dmax=0.50)={crn_050['eps2_P_betting']:.4f}, bet(Dmax=1.00)={crn_100['eps2_P_betting']:.4f}, maxD={crn_050['D_max_emp']:.4f}", flush=True)

        # Build job list for this mu (20 trials per configuration!)
        jobs = []
        # Suite 1: R4 across all 6 observables (B=0.376)
        for obs in obs_r4:
            for tr in range(20):
                jobs.append(("R4_obs", obs, "R4", tr, 0.376, 0.0, 0.05))
        # Suite 2: Null R1 (Py8) & R3 (HW7) across 4 key observables (B=0.376)
        for obs in obs_null:
            for sc_nm in ("R1", "R3"):
                for tr in range(20):
                    jobs.append(("Null", obs, sc_nm, tr, 0.376, 0.0, 0.05))
        # Suite 3: R5-JES (+2.5% JES) with BOTH plug-in CRN & strict betting P0->P transfer (alpha_cert=0.045, delta_crn=0.005 -> total 0.05!)
        eps_plug = crn_050["eps2_P0_raw"]
        eps_bet = crn_050["eps2_P_betting"] if crn_050["frac_above_Dmax"] == 0.0 else crn_100["eps2_P_betting"]
        for obs in obs_jes:
            for tr in range(20):
                jobs.append(("R5_JES_plugin", obs, "R5_JES", tr, 0.376, eps_plug, 0.05))
                jobs.append(("R5_JES_betting", obs, "R5_JES", tr, 0.376, eps_bet, 0.045))

        with ProcessPoolExecutor(max_workers=16, initializer=_init_worker, initargs=(mu,)) as ex:
            all_rows = list(ex.map(_run_trial, jobs))

        mu_dict = {"R4_obs": {}, "R1_null": {}, "R3_hw7": {}, "R5_JES_plugin": {}, "R5_JES_betting": {}}
        for obs in obs_r4:
            sub = [r for r in all_rows if r["suite"] == "R4_obs" and r["obs"] == obs]
            agg = aggregate(sub)
            mu_dict["R4_obs"][obs] = agg
            print(f"  [R4  {obs:15s}] rho={agg['rho_mean']:.2f} (th -{agg['theory_asymp_k2_gain_pct']:.1f}%) | "
                  f"k1={agg['w_k1_mean']:.3f} FL={agg['w_fl_split_mean']:.3f} k2={agg['w_k2_mean']:.3f} "
                  f"(vs k1 -{agg['gain_k2_vs_k1_pct']:.1f}%, vs FL -{agg['gain_k2_vs_fl_split_pct']:.1f}%, wins {agg['wins_k2_vs_k1']}/{agg['wins_k2_vs_fl_split']}) | "
                  f"excl Py8: k1={agg['excl_py8_k1']} FL={agg['excl_py8_fl_split']} k2={agg['excl_py8_k2']}/20", flush=True)
        for obs in obs_null:
            for sc_nm, key in [("R1", "R1_null"), ("R3", "R3_hw7")]:
                sub = [r for r in all_rows if r["suite"] == "Null" and r["obs"] == obs and r["scen"] == sc_nm]
                agg = aggregate(sub)
                mu_dict[key][obs] = agg
                print(f"  [{sc_nm:2s}  {obs:15s}] rho={agg['rho_mean']:.2f} | k2 vs k1 -{agg['gain_k2_vs_k1_pct']:.1f}%, vs FL -{agg['gain_k2_vs_fl_split_pct']:.1f}% | "
                      f"cov k2={agg['cov_k2']}/20 k1={agg['cov_k1']}/20 FL={agg['cov_fl_split']}/20", flush=True)
        for st_nm in ("R5_JES_plugin", "R5_JES_betting"):
            for obs in obs_jes:
                sub = [r for r in all_rows if r["suite"] == st_nm and r["obs"] == obs]
                agg = aggregate(sub)
                mu_dict[st_nm][obs] = agg
                print(f"  [{st_nm:14s} {obs:9s}] rho={agg['rho_mean']:.2f} eps2={agg['eps2']:.4f} | "
                      f"k1={agg['w_k1_mean']:.2f} FL={agg['w_fl_split_mean']:.2f} k2={agg['w_k2_mean']:.2f} "
                      f"(vs k1 -{agg['gain_k2_vs_k1_pct']:.1f}%, vs FL -{agg['gain_k2_vs_fl_split_pct']:.1f}%, wins {agg['wins_k2_vs_k1']}/{agg['wins_k2_vs_fl_split']}) | "
                      f"cov k2={agg['cov_k2']}/20", flush=True)

        results["by_mu"][str(mu)] = mu_dict
        print(f"  -- mu={mu} analyzed in {time.time()-t_mu:.1f}s --", flush=True)

    results["wall_s"] = time.time() - t0
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\n=== ALL HL-LHC CMS PHASE-II PUPPI BENCHMARKS SAVED TO {OUT} in {results['wall_s']:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
