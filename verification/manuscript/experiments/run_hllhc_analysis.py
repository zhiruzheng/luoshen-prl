import os, sys, time, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm as sp_norm

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
HDIR = BASE / "hllhc_pu"
PDIR = HDIR / "prod_data"
OUT = BASE / "reruns" / "hllhc_guarded.json"
for _p in (Path(__file__).resolve().parent.parent / "src", Path(__file__).resolve().parent, BASE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from luoshen_checks import calibrate_crn, write_json, require
from run_inpac_v9_geant4_closure import absorbing_design_mats, safe_g_range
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

def _packed(y, has):
    has = np.asarray(has)
    require(has.dtype == np.bool_ and has.shape == (len(y),) and
            y.shape == (len(y),6) and np.isfinite(y[has]).all(), "invalid detector data")
    return np.column_stack([np.where(has[:,None], y, 0.), has]).astype(float)


def _design(family, packed, need_derivs):
    return absorbing_design_mats(family, packed[:,:6], packed[:,6].astype(bool), need_derivs)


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
    # Keep all truth-selected rows. Never condition on passing both detector draws.
    xp, xe = dn["X_pair"].astype(float), dn["X_extra"].astype(float)
    yp = _packed(dn["Y1_pair"], dn["pass1_pair"])
    ye = _packed(dn["Y1_extra"], dn["pass1_extra"])
    require(len(xp)==len(yp) and len(xe)==len(ye), "event alignment")
    _DATA.clear()
    _DATA.update(mu=mu, Xp=xp, Y1p=yp,
                 Y2p=_packed(dn["Y2_pair"],dn["pass2_pair"]),
                 Yjp=_packed(dn["Y1_jes_pair"],dn["passj_pair"]),
                 X32=np.vstack([xp,xe]), Y32=np.vstack([yp,ye]))
    require(len(xp)==len(_DATA["Y2p"])==len(_DATA["Yjp"]), "replica alignment")
    for k in ("py8","py8_jes","zw","hw7"):
        _DATA["X_"+k] = dt["X_"+k.replace("_jes","")].astype(float)
        _DATA["Y_"+k] = _packed(dt["Y_"+k], dt["pass_"+k])
        require(len(_DATA["X_"+k])==len(_DATA["Y_"+k]), "target alignment")


def _run_trial(job):
    suite, obs_name, scen, tr, B_val, eps2_val, alpha_cert = job
    D = _DATA
    cap, eps2_val, jump = eps2_val, 0.0, 0.0
    cal = None
    seed = 70000 + 1000 * D["mu"] + 137 * tr + (sum(ord(c) for c in (obs_name + scen)) % 997)
    rng = np.random.default_rng(seed)

    # Equal budget N = 32,000 detector calls (or exact available min(16000, len(Xp))*2 so k=2 and k=1 match to the exact call!)
    M_PAIR = min(16000, len(D["Xp"]), len(D["X32"]) // 2)
    N_CALLS = 2 * M_PAIR

    p_pair = rng.permutation(len(D["Xp"]))[:M_PAIR]
    # Common training prefix: metric/calibration rows may not enter either certification fold.
    prefix = p_pair[:M_PAIR//4]
    remainder = np.setdiff1d(np.arange(len(D["X32"])), prefix)
    p_sing = np.r_[prefix,rng.permutation(remainder)[:N_CALLS-len(prefix)]]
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
    n_scale = n_tr_p//2
    ref = Y16_1[:n_scale]
    ref = ref[ref[:,6]>0,:6]
    require(len(ref)>=2, "insufficient accepted training inputs")
    sd_y = np.maximum(np.std(ref,axis=0),1e-6)
    if scen == "R5_JES":
        i = p_pair[n_scale:n_tr_p]
        y, j = D["Y1p"][i], D["Yjp"][i]
        cal = calibrate_crn(y[:,:6],y[:,6].astype(bool),j[:,:6],j[:,6].astype(bool),
                            sd_y, B_val, cap, delta=0.005)
        plugin = suite=="R5_JES_plugin"
        eps2_val = cal["eps2_plugin" if plugin else "eps2"]
        jump = cal["flip_rate" if plugin else "exception_hi"]
    fam = C2FlatAdditiveSpline.create(ref, sd_y=sd_y)
    A0_1t, A1_1t, A2_1t = _design(fam, Y16_1[:n_tr_p], need_derivs=True)
    A0_2t, _, _ = _design(fam, Y16_2[:n_tr_p], need_derivs=False)
    A0_1c, _, _ = _design(fam, Y16_1[n_tr_p:], need_derivs=False)
    A0_2c, _, _ = _design(fam, Y16_2[n_tr_p:], need_derivs=False)
    A0_qt, A1_qt, _ = _design(fam, Yq[:n_tr_q], need_derivs=True)
    A0_qc, A1_qc, _ = _design(fam, Yq[n_tr_q:], need_derivs=True)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = _design(fam, Y32[:n_tr_s1], need_derivs=True)
    A0_s1c, _, _ = _design(fam, Y32[n_tr_s1:], need_derivs=False)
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
        safe_g_range(br2["g_range"]), br2["L_g"], br2["beta_g"], B_val, 0.0, eps2_val,
        transport_mode=br2["mode"], alphas=(alpha_cert,), h_bounds=(0.0, 1.0),
    )[alpha_cert]
    gr2 = safe_g_range(br2["g_range"])
    pad2 = jump*(gr2[1]-gr2[0])
    lo2, hi2 = max(0.,c2["lo"]-pad2)*sc, min(1.,c2["hi"]+pad2)*sc

    # Plug-in ratio rho = E[Var(g|X)] / E[r_g^2] on held-out pairs
    R1c, R2c = h16[n_tr_p:] - g1c, h16[n_tr_p:] - g2c
    e_rg2 = float(np.mean(R1c * R2c))
    require(e_rg2>0, "rho undefined for nonpositive cross moment")
    e_varg = max(0.0, 0.5 * float(np.mean((g1c - g2c) ** 2)))
    sd_rg, sd_varg = float(np.sqrt(e_rg2)) * sc, float(np.sqrt(e_varg)) * sc
    rho = float(e_varg / e_rg2)
    w_res2 = 2.0 * B_val * sd_rg
    w_det2 = 2.0 * (eps2_val * float(np.sqrt(np.mean(gsq_c))) + 0.5 * br2["beta_g"] * eps2_val**2 + pad2) * sc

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
        safe_g_range(br1["g_range"]), br1["L_g"], br1["beta_g"], B_val, 0.0, eps2_val,
        transport_mode=br1["mode"], alphas=(alpha_cert,), h_bounds=(0.0, 1.0),
    )[alpha_cert]
    gr1 = safe_g_range(br1["g_range"])
    pad1 = jump*(gr1[1]-gr1[0])
    lo1, hi1 = max(0.,c1["lo"]-pad1)*sc, min(1.,c1["hi"]+pad1)*sc
    r_c1 = h32[n_tr_s1:] - gs1c
    sd_R1 = float(np.sqrt(np.mean(r_c1**2))) * sc
    w_res1 = 2.0 * B_val * sd_R1
    w_det1 = 2.0 * (eps2_val * float(np.sqrt(np.mean(gsq_c1))) + 0.5 * br1["beta_g"] * eps2_val**2 + pad1) * sc

    # 3) Matched-uncertainty-set FLCI (32k x 1, split AND optimistic no-split)
    est_sp = float(np.mean(gqc1) + np.mean(r_c1))
    se_sp = float(np.sqrt(np.var(gqc1, ddof=1) / len(gqc1) + np.var(r_c1, ddof=1) / len(r_c1)))
    det_bias_sp = eps2_val * float(np.sqrt(np.mean(gsq_c1))) + 0.5 * br1["beta_g"] * eps2_val**2 + pad1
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
    det_bias_ns = eps2_val * float(np.sqrt(np.mean(gsq_all))) + 0.5 * br1["beta_g"] * eps2_val**2 + pad1
    b_ns = B_val * float(np.sqrt(np.mean(r_all**2))) + det_bias_ns
    hw_ns = flci_cv(b_ns / max(se_ns, 1e-12), alpha=alpha_cert) * se_ns
    lo_fns, hi_fns = (est_ns - hw_ns) * sc, (est_ns + hw_ns) * sc

    def excl(lo, hi, target_v):
        return (lo > target_v) or (hi < target_v)

    return {
        "crn": cal, "actual_calls": N_CALLS, "suite": suite, "obs": obs_name, "scen": scen, "tr": tr, "B": B_val, "eps2": eps2_val,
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
        "B": rows[0]["B"], "eps2": float(np.mean([r["eps2"] for r in rows])),
        "trial_crn": [r["crn"] for r in rows], "actual_calls": rows[0]["actual_calls"],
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
        results["crn_jes25_by_mu"][str(mu)] = {"cap":1., "scope":"pointwise per trial, see trial_crn"}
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
        # The sixth job argument is the fixed squared-distance threshold.
        eps_plug = eps_bet = 1.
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
    write_json(OUT, results)
    print(f"\n=== ALL HL-LHC CMS PHASE-II PUPPI BENCHMARKS SAVED TO {OUT} in {results['wall_s']:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
