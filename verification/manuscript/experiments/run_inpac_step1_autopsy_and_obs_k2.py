import os
import json, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm as sp_norm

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
from run_inpac_q4_info_limit_audit import UniversalKernel6D, fit_psd_paired_ridge

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
OUT = BASE / "results_real_cpp_k2/real_cpp_step1_autopsy_and_obs_k2.json"

FEAT15 = [
    "Mass", "PT", "Tau21", "SoftDropMass", "NConst", "AbsEta",
    "f_ch", "log_EhadOverEem", "jet_width", "MET_along_jet",
    "m_track", "f_pT_track", "f_E_photon", "f_E_nhad", "MET_mag",
]

def ak_cv(t: float, alpha: float = 0.05) -> float:
    t = abs(float(t))
    if t < 1e-9:
        return float(sp_norm.ppf(1.0 - alpha / 2.0))
    lo = max(0.0, t + float(sp_norm.ppf(1.0 - alpha)) - 1e-4)
    hi = t + float(sp_norm.ppf(1.0 - alpha / 2.0)) + 1e-4
    return float(brentq(lambda c: float(sp_norm.cdf(c - t) - sp_norm.cdf(-c - t)) - (1.0 - alpha), lo, hi))

def eval_obs(X, name):
    m, msd, t21 = X[:, 0], X[:, 3], X[:, 2]
    if name == "mean_mass":
        return np.clip(m, 0.0, 160.0) / 160.0, 160.0, False
    if name == "mean_mSD":
        return np.clip(msd, 0.0, 160.0) / 160.0, 160.0, False
    if name == "W_1D_step":
        return ((m >= 68.0) & (m <= 92.0)).astype(float), 1.0, True
    if name == "W_1D_m_smooth":
        return np.exp(-0.5 * ((m - 80.4) / 10.0) ** 2), 1.0, False
    if name == "W_1D_mSD_step":
        return ((msd >= 62.0) & (msd <= 90.0)).astype(float), 1.0, True
    if name == "W_1D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 76.0) / 14.0) ** 2), 1.0, False
    if name == "W_2D_smooth":
        return np.exp(-0.5 * ((m - 80.4) / 14.0) ** 2) / (1.0 + np.exp((t21 - 0.55) / 0.08)), 1.0, False
    if name == "W_2D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 76.0) / 14.0) ** 2) / (1.0 + np.exp((t21 - 0.55) / 0.08)), 1.0, False
    if name == "bin_72_84":
        return ((m >= 72.0) & (m < 84.0)).astype(float), 1.0, True
    if name == "bin_84_98":
        return ((m >= 84.0) & (m < 98.0)).astype(float), 1.0, True
    if name == "bin_74_86_narrow":
        return ((m >= 74.0) & (m < 86.0)).astype(float), 1.0, True
    raise ValueError(name)

def part1a_witness_autopsy():
    d15 = np.load(BASE / "prod_data/nom_monash_k2_micro15d.npz")
    X, Y1, Y2 = d15["X"].astype(float), d15["Y1"].astype(float), d15["Y2"].astype(float)
    rng = np.random.default_rng(20261218)
    perm = rng.permutation(len(X))
    X_f, Y1_f, Y2_f = X[perm[:4000]], Y1[perm[:4000]], Y2[perm[:4000]]
    X_v, Y1_v, Y2_v = X[perm[4000:6000]], Y1[perm[4000:6000]], Y2[perm[4000:6000]]
    X_tr, Y1_tr, Y2_tr = X[perm[:6000]], Y1[perm[:6000]], Y2[perm[:6000]]
    X_te, Y1_te, Y2_te = X[perm[6000:]], Y1[perm[6000:]], Y2[perm[6000:]]

    h_f, h_v = np.clip(X_f[:, 0], 0, 160) / 160.0, np.clip(X_v[:, 0], 0, 160) / 160.0
    h_tr, h_te = np.clip(X_tr[:, 0], 0, 160) / 160.0, np.clip(X_te[:, 0], 0, 160) / 160.0

    uk6 = UniversalKernel6D.fit(Y1_f[:, :6], n_centers=180, seed=2026)
    lams = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    w6k, _, _ = fit_psd_paired_ridge(uk6.design(Y1_f[:, :6]), uk6.design(Y2_f[:, :6]), h_f,
                                     uk6.design(Y1_v[:, :6]), uk6.design(Y2_v[:, :6]), h_v, lams)
    g1_tr, g2_tr = uk6.design(Y1_tr[:, :6]) @ w6k, uk6.design(Y2_tr[:, :6]) @ w6k
    g1_te, g2_te = uk6.design(Y1_te[:, :6]) @ w6k, uk6.design(Y2_te[:, :6]) @ w6k

    Y1l_tr = np.hstack([np.ones((len(h_tr), 1)), Y1_tr[:, :6]])
    Y2l_tr = np.hstack([np.ones((len(h_tr), 1)), Y2_tr[:, :6]])
    H_lin = 0.5 * (Y1l_tr.T @ Y2l_tr + Y2l_tr.T @ Y1l_tr) / len(h_tr) + 1e-6 * np.eye(7)
    beta_lin = np.linalg.solve(H_lin, 0.5 * (Y2l_tr.T @ (h_tr - g1_tr) + Y1l_tr.T @ (h_tr - g2_tr)) / len(h_tr))

    r1_tr = (h_tr - g1_tr) - Y1l_tr @ beta_lin
    mu_r, sd_r = float(np.mean(r1_tr)), float(np.std(r1_tr, ddof=1))
    Y1l_te = np.hstack([np.ones((len(h_te), 1)), Y1_te[:, :6]])
    Y2l_te = np.hstack([np.ones((len(h_te), 1)), Y2_te[:, :6]])
    z1_te = np.clip((h_te - g1_te - Y1l_te @ beta_lin - mu_r) / sd_r, -3.5, 3.5)
    z2_te = np.clip((h_te - g2_te - Y2l_te @ beta_lin - mu_r) / sd_r, -3.5, 3.5)

    def chi2_unb(c):
        e1, e2 = np.exp(c * z1_te), np.exp(c * z2_te)
        w1, w2 = e1 / np.mean(e1), e2 / np.mean(e2)
        return float(np.sqrt(max(0.0, np.mean((w1 - 1.0) * (w2 - 1.0)))))

    out_r = {}
    for B_tgt in [0.376, 0.465]:
        c_star = float(brentq(lambda c: chi2_unb(c) - B_tgt, 0.01, 1.5))
        ep1 = np.exp(c_star * z1_te); pp = ep1 / np.sum(ep1)
        em1 = np.exp(-c_star * z1_te); pm = em1 / np.sum(em1)
        truth_autopsy = {}
        for j, fn in enumerate(FEAT15[:6]):
            mp_v, mm_v = float(pp @ X_te[:, j]), float(pm @ X_te[:, j])
            m0_v, sd0_v = float(np.mean(X_te[:, j])), float(np.std(X_te[:, j], ddof=1))
            truth_autopsy[fn] = {
                "mean_P0": m0_v, "sd_P0": sd0_v, "mean_Pplus": mp_v, "mean_Pminus": mm_v,
                "delta": mp_v - mm_v, "delta_in_sd": (mp_v - mm_v) / max(sd0_v, 1e-12),
            }
        reco15_autopsy = {}
        for j, fn in enumerate(FEAT15):
            mp_v, mm_v = float(pp @ Y2_te[:, j]), float(pm @ Y2_te[:, j])
            m0_v, sd0_v = float(np.mean(Y2_te[:, j])), float(np.std(Y2_te[:, j], ddof=1))
            reco15_autopsy[fn] = {
                "mean_P0": m0_v, "sd_P0": sd0_v, "mean_Pplus": mp_v, "mean_Pminus": mm_v,
                "delta": mp_v - mm_v, "delta_in_sd": (mp_v - mm_v) / max(sd0_v, 1e-12),
            }
        corrs = {FEAT15[j]: float(np.corrcoef(z1_te, Y2_te[:, j])[0, 1]) for j in range(6, 15)}
        out_r[f"B_{B_tgt}"] = {
            "c": c_star, "B_chi2_plus": chi2_unb(c_star), "B_chi2_minus": chi2_unb(-c_star),
            "truth_6D_shifts": truth_autopsy,
            "reco_15D_indep_seed_Y2_shifts": reco15_autopsy,
            "corr_residual_with_micro9_Y2": corrs,
        }
    return out_r

_G = {}
def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    _G.update(payload)

def _run_obs_trial(job):
    obs_name, tr, B_val = job
    X_all, Y1_all, Y2_all = _G["X_all"], _G["Y1_all"], _G["Y2_all"]
    Y_r4 = _G["Y_r4"]
    sd_y = _G["sd_y"]

    rng = np.random.default_rng(88000 + 137 * tr + (sum(ord(c) for c in obs_name) % 991))
    p_nom = rng.permutation(len(X_all))
    idx32 = p_nom[:32000]
    idx16 = idx32[:16000]
    X32, Y32 = X_all[idx32], Y1_all[idx32]
    X16, Y16_1, Y16_2 = X_all[idx16], Y1_all[idx16], Y2_all[idx16]
    Yq = Y_r4[rng.permutation(len(Y_r4))]

    h32, sc, is_bin = eval_obs(X32, obs_name)
    h16, _, _ = eval_obs(X16, obs_name)
    h_lv = (0.0, 1.0) if is_bin else None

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

    # 1) Luoshen k=2 (16k x 2)
    br2 = fam.fit_paired_bridge(h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                                B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                                m_cert=M_PAIR - n_tr_p, nQ_cert=N_OBS - n_tr_q, alpha=0.05)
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

    # Unbiased residual & detector-jitter diagnostics on held-out 12k pairs
    R1c, R2c = h16[n_tr_p:] - g1c, h16[n_tr_p:] - g2c
    e_rg2 = max(1e-10, float(np.mean(R1c * R2c)))
    e_varg = max(0.0, 0.5 * float(np.mean((g1c - g2c) ** 2)))
    sd_rg, sd_varg = float(np.sqrt(e_rg2)), float(np.sqrt(e_varg))
    rho = e_varg / e_rg2
    w_res2 = 2.0 * B_val * sd_rg * sc

    # 2) Archival Luoshen k=1 (32k x 1)
    br1 = fam.fit_s1_bridge(h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1,
                            B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                            m_cert=N_CALLS - n_tr_s1, nQ_cert=N_OBS - n_tr_q, alpha=0.05)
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

    # 3) FLCI (32k x 1, split: 8k train / 24k cert + 9k data)
    r_c1 = h32[n_tr_s1:] - gs1c
    est_sp = float(np.mean(gqc1) + np.mean(r_c1))
    se_sp = float(np.sqrt(np.var(gqc1, ddof=1) / len(gqc1) + np.var(r_c1, ddof=1) / len(r_c1)))
    b_sp = float(B_val * np.std(r_c1, ddof=1))
    hw_sp = ak_cv(b_sp / max(se_sp, 1e-12), 0.05) * se_sp
    fl_sp_lo, fl_sp_hi = (est_sp - hw_sp) * sc, (est_sp + hw_sp) * sc

    # 4) FLCI (32k x 1, optimistic no-split: full 32k MC + 12k data)
    A0_all, _, _ = fam.design_mats(Y32, need_derivs=False)
    A0_qall, _, _ = fam.design_mats(Yq, need_derivs=False)
    g_all = A0_all @ br1["w"]
    gq_all = A0_qall @ br1["w"]
    r_all = h32 - g_all
    est_ns = float(np.mean(gq_all) + np.mean(r_all))
    se_ns = float(np.sqrt(np.var(gq_all, ddof=1) / len(gq_all) + np.var(r_all, ddof=1) / len(r_all)))
    b_ns = float(B_val * np.std(r_all, ddof=1))
    hw_ns = ak_cv(b_ns / max(se_ns, 1e-12), 0.05) * se_ns
    fl_ns_lo, fl_ns_hi = (est_ns - hw_ns) * sc, (est_ns + hw_ns) * sc

    return {
        "obs": obs_name, "B": B_val, "tr": tr,
        "w_k1": hi1 - lo1, "lo_k1": lo1, "hi_k1": hi1,
        "w_k2": hi2 - lo2, "lo_k2": lo2, "hi_k2": hi2,
        "w_fl_sp": fl_sp_hi - fl_sp_lo, "lo_fl_sp": fl_sp_lo, "hi_fl_sp": fl_sp_hi,
        "w_fl_ns": fl_ns_hi - fl_ns_lo, "lo_fl_ns": fl_ns_lo, "hi_fl_ns": fl_ns_hi,
        "sd_rg": sd_rg * sc, "sd_varg": sd_varg * sc, "rho": rho, "w_res2": w_res2,
    }

if __name__ == "__main__":
    t0 = time.time()
    print("=== Running Part 1A: Witness B 15D Physical Composition Autopsy ===", flush=True)
    p1a = part1a_witness_autopsy()
    print("  Part 1A done in %.1fs" % (time.time() - t0), flush=True)
    b465 = p1a["B_0.465"]
    print("  --- Witness B (B=0.465, 12k micro15d split) Truth & Independent-Seed Y2 Shifts ---")
    print("  Truth m_gen: %.2f vs %.2f (delta=%.2f GeV)" % (
        b465["truth_6D_shifts"]["Mass"]["mean_Pplus"],
        b465["truth_6D_shifts"]["Mass"]["mean_Pminus"],
        b465["truth_6D_shifts"]["Mass"]["delta"]))
    for fn in FEAT15:
        r = b465["reco_15D_indep_seed_Y2_shifts"][fn]
        c_str = f" corr={b465['corr_residual_with_micro9_Y2'][fn]:+.3f}" if fn in b465["corr_residual_with_micro9_Y2"] else ""
        print(f"    {fn:16s}: P0={r['mean_P0']:7.3f} (sd={r['sd_P0']:6.3f}) | P+={r['mean_Pplus']:7.3f} vs P-={r['mean_Pminus']:7.3f} | delta={r['delta']:+7.3f} ({r['delta_in_sd']:+.2f} SD){c_str}", flush=True)

    print("\n=== Running Part 1B: 20-trial k=1 vs k=2 vs FLCI across 12 Observable Specs ===", flush=True)
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    d_r1 = np.load(BASE / "prod_data/obs_closure_monash.npz")
    d_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")
    d_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")

    X_all, Y1_all, Y2_all = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    sd_y = np.std(Y1_all, axis=0, ddof=1)

    rng0 = np.random.default_rng(777)
    iq = rng0.choice(len(d_r1["Y"]), 10200, replace=False)
    iw = rng0.choice(len(d_zw["Y"]), 1800, replace=False)
    X_r4 = np.vstack([d_r1["X"][iq], d_zw["X"][iw]]).astype(float)
    Y_r4 = np.vstack([d_r1["Y"][iq], d_zw["Y"][iw]]).astype(float)

    obs_specs = [
        ("mean_mass", 0.376),
        ("mean_mSD", 0.376),
        ("W_1D_step", 0.376),
        ("W_1D_m_smooth", 0.376),
        ("W_1D_mSD_step", 0.376),
        ("W_1D_mSD_smooth", 0.376),
        ("W_2D_smooth", 0.376),
        ("W_2D_mSD_smooth", 0.376),
        ("W_2D_mSD_smooth", 0.185),
        ("bin_72_84", 0.376),
        ("bin_84_98", 0.376),
        ("bin_74_86_narrow", 0.376),
    ]
    truths = {}
    for oname, _ in obs_specs:
        if oname not in truths:
            h_p, sc, _ = eval_obs(d_r1["X"].astype(float), oname)
            h_h, _, _ = eval_obs(d_r3["X"].astype(float), oname)
            h_4, _, _ = eval_obs(X_r4, oname)
            truths[oname] = {
                "Py8": float(np.mean(h_p) * sc),
                "HW7": float(np.mean(h_h) * sc),
                "R4": float(np.mean(h_4) * sc),
                "delta_sig_Py8": float(abs(np.mean(h_4) - np.mean(h_p)) * sc),
            }

    jobs = [(oname, tr, Bv) for (oname, Bv) in obs_specs for tr in range(20)]
    payload = {"X_all": X_all, "Y1_all": Y1_all, "Y2_all": Y2_all, "Y_r4": Y_r4, "sd_y": sd_y}

    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn"),
                             initializer=_init_w, initargs=(payload,)) as ex:
        res_all = list(ex.map(_run_obs_trial, jobs))

    summary = {}
    for oname, Bv in obs_specs:
        key = f"{oname}_B{Bv:.3f}"
        sub = [r for r in res_all if r["obs"] == oname and abs(r["B"] - Bv) < 1e-6]
        tp, th = truths[oname]["Py8"], truths[oname]["HW7"]
        w1 = np.array([r["w_k1"] for r in sub])
        w2 = np.array([r["w_k2"] for r in sub])
        wf = np.array([r["w_fl_sp"] for r in sub])
        wn = np.array([r["w_fl_ns"] for r in sub])
        rho_m = float(np.mean([r["rho"] for r in sub]))
        wres_m = float(np.mean([r["w_res2"] for r in sub]))
        sar = truths[oname]["delta_sig_Py8"] / max(wres_m, 1e-12)

        def excl_counts(lo_k, hi_k):
            p_ex = sum(1 for r in sub if (r[lo_k] > tp or r[hi_k] < tp))
            b_ex = sum(1 for r in sub if ((r[lo_k] > tp or r[hi_k] < tp) and (r[lo_k] > th or r[hi_k] < th)))
            return int(p_ex), int(b_ex)

        ex_k1, ex_k2 = excl_counts("lo_k1", "hi_k1"), excl_counts("lo_k2", "hi_k2")
        ex_fl, ex_fn = excl_counts("lo_fl_sp", "hi_fl_sp"), excl_counts("lo_fl_ns", "hi_fl_ns")

        summary[key] = {
            "obs": oname, "B": Bv, "truth": truths[oname],
            "sd_rg_mean": float(np.mean([r["sd_rg"] for r in sub])),
            "sd_varg_mean": float(np.mean([r["sd_varg"] for r in sub])),
            "rho_var_over_rg2": rho_m,
            "theory_asymp_k2_gain_pct": float((1.0 - 1.0 / np.sqrt(1.0 + rho_m)) * 100.0),
            "SAR_sig_over_Wres": float(sar),
            "w_k1_mean": float(np.mean(w1)),
            "w_k2_mean": float(np.mean(w2)),
            "w_fl_split_mean": float(np.mean(wf)),
            "w_fl_nosplit_mean": float(np.mean(wn)),
            "gain_k2_vs_k1_pct": float((1.0 - np.mean(w2) / np.mean(w1)) * 100.0),
            "gain_k2_vs_fl_split_pct": float((1.0 - np.mean(w2) / np.mean(wf)) * 100.0),
            "gain_k2_vs_fl_nosplit_pct": float((1.0 - np.mean(w2) / np.mean(wn)) * 100.0),
            "wins_k2_vs_k1_of_20": int(np.sum(w2 < w1)),
            "wins_k2_vs_fl_split_of_20": int(np.sum(w2 < wf)),
            "excl_Py8_Both_k1": list(ex_k1),
            "excl_Py8_Both_k2": list(ex_k2),
            "excl_Py8_Both_fl_split": list(ex_fl),
            "excl_Py8_Both_fl_nosplit": list(ex_fn),
        }

    out_obj = {"part1a_witness_autopsy": p1a, "part1b_obs_k1_vs_k2_vs_flci": summary, "wall_s": time.time() - t0}
    OUT.write_text(json.dumps(out_obj, indent=2, allow_nan=False), encoding="utf-8")
    print("\nDONE ALL STEP 1 in %.1fs" % (time.time() - t0), flush=True)
    for k, v in summary.items():
        print(f"  {k:24s} | rho={v['rho_var_over_rg2']:5.2f} (th -{v['theory_asymp_k2_gain_pct']:4.1f}%) | "
              f"k1={v['w_k1_mean']:.4f} k2={v['w_k2_mean']:.4f} FLsp={v['w_fl_split_mean']:.4f} | "
              f"vs_k1={-v['gain_k2_vs_k1_pct']:+5.1f}% vs_FL={-v['gain_k2_vs_fl_split_pct']:+5.1f}% | "
              f"Excl(Py8/Both) k1={v['excl_Py8_Both_k1']} k2={v['excl_Py8_Both_k2']} FL={v['excl_Py8_Both_fl_split']} | SAR={v['SAR_sig_over_Wres']:.2f}",
              flush=True)
