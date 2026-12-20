"""Final PRL Closure Suite on INPAC:
  Closure A: Conditional finite-sample CRN P_0 -> P Transfer Bound (ZERO Gaussian/3-SE approximation!)
             - Closed-form Maurer-Pontil (2009) Empirical-Bernstein UCB on D in [0, D_max] & U=(D-c0)^2 in [0, M_U]
             - Exact Predictable-Betting Supermartingale UCB (Waudby-Smith & Ramdas 2024 / Theorem 4 math!)
             - Re-runs exact 20-trial R5 strict-transfer k=1 vs k=2 paired width comparison with the exact non-asymptotic eps2_P_bet!
  Closure B: Constructive Physics Verification — Adding Microscopic-Composition-Sensitive Real CMS Detector Features!
             - Generates 12,000 real C++ Pythia 8.310 + Delphes 3.5.1 CMS (k=2) pairs across 24 parallel cores
               saving full Track, EFlowPhoton, EFlowNeutralHadron, MissingET, and Jet branches!
             - Extracts Baseline 6D vs 10D (+f_ch, EhadOverEem, MET_along, width) vs 15D (+m_track, f_pT_track, f_E_photon, f_E_nhad, MET_mag)
             - Measures strictly out-of-sample (6k train / 6k held-out) empirical oracle residual floor SD(r_g),
               3-way variance decomposition, and constructive Witness B invisible gap across feature sets!
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t as sp_t, beta as sp_beta
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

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

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
from coverage_ledger import make_series, count_hits
M_CAP = 160.0
N_CALLS = 32000
M_PAIR = 16000
N_OBS = 12000


# =============================================================================
# CLOSURE A: Conditional finite-sample CRN Transfer UCB
# =============================================================================
def maurer_pontil_eb_ucb(Z: np.ndarray, M: float, delta: float) -> float:
    """Exact non-asymptotic Maurer & Pontil (COLT 2009, Thm 4) Empirical-Bernstein UCB
    for i.i.d. Z in [0, M]: P(E[Z] > UCB) <= delta for ALL finite n >= 2.
    """
    n = len(Z)
    if n < 2 or not 0 < delta < 1 or not np.isfinite(M) or M <= 0 or np.ndim(Z)!=1:
        raise ValueError("invalid sample, cap or error probability")
    if not (float(np.min(Z)) >= -1e-12 and float(np.max(Z)) <= M + 1e-12):
        raise ValueError('invariant violated: float(np.min(Z)) >= -1e-12 and float(np.max(Z)) <= M + 1e-12')
    zc = np.clip(Z, 0.0, M)
    mu_hat = float(np.mean(zc))
    v_hat = float(np.var(zc, ddof=1))
    lg = float(np.log(2.0 / delta))
    return float(min(M, mu_hat + np.sqrt(2.0 * v_hat * lg / n) + (7.0 * M * lg) / (3.0 * (n - 1))))


def predictable_betting_ucb(Z: np.ndarray, M: float, delta: float, seed: int = 2026) -> float:
    """Conditional finite-sample Predictable-Betting Supermartingale UCB
    (Waudby-Smith & Ramdas 2024; exact Theorem 4 martingale math) for i.i.d. Z in [0, M].

    Under H_0: E[Z] >= mu, for any predictable sequence 0 <= lam_t <= 1 / (M - mu):
      K_n(mu) = prod_{t=1}^n (1 - lam_t * (Z_t - mu)) >= 0
    satisfies E[K_n(mu)] <= 1, hence P(K_n(mu) >= 1/delta) <= delta EXACTLY!
    """
    n = len(Z)
    if n < 2 or not 0 < delta < 1 or not np.isfinite(M) or M <= 0 or np.ndim(Z)!=1:
        raise ValueError("invalid sample, cap or error probability")
    if not (float(np.min(Z)) >= -1e-12 and float(np.max(Z)) <= M + 1e-12):
        raise ValueError('invariant violated: float(np.min(Z)) >= -1e-12 and float(np.max(Z)) <= M + 1e-12')
    rng = np.random.default_rng(seed)
    z = np.clip(Z[rng.permutation(n)], 0.0, M)

    # Strictly predictable running variance estimate using ONLY past observations Z_1..Z_{t-1}
    # Start with prior variance (0.15*M)^2 at t=1 (deterministic, zero data leakage!)
    csum = np.concatenate([[0.0], np.cumsum(z[:-1])])
    csum2 = np.concatenate([[0.0], np.cumsum((z[:-1]) ** 2)])
    idx = np.arange(n, dtype=float)
    # Regularized predictable variance: (prior_n * (0.15*M)^2 + sum_{s<t} (z_s - mean_{s<t})^2) / (prior_n + t - 1)
    prior_n = 10.0
    prior_v = (0.15 * M) ** 2
    mean_prev = np.where(idx > 0, csum / np.maximum(idx, 1.0), 0.5 * M)
    ss_prev = np.maximum(0.0, csum2 - idx * (mean_prev ** 2))
    v_pred = (prior_n * prior_v + ss_prev) / (prior_n + idx)
    lam_raw = np.sqrt(2.0 * np.log(1.0 / delta) / (n * np.maximum(v_pred, 1e-12)))

    thresh = float(np.log(1.0 / delta))

    def log_capital(mu: float) -> float:
        gap = max(M - mu, 1e-12)
        lam = np.minimum(lam_raw, 0.75 / gap)
        factors = 1.0 - lam * (z - mu)
        if np.any(factors <= 0.0):
            return -np.inf
        return float(np.sum(np.log(factors)))

    # Bisection on [mean(z), M]: log_capital(mu) is increasing in mu for mu >= mean(z)
    lo = float(np.mean(z))
    hi = M
    if log_capital(hi) < thresh:
        return M
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if log_capital(mid) >= thresh:
            hi = mid
        else:
            lo = mid
    return float(hi)


def split_calibration(nom, crn):
    # The Run-2 merge script takes CRN from nominal shards 00..05.
    # Verify this mapping and reserve that prefix plus a separate metric pilot.
    nc = len(crn["X"])
    if not (nc >= 2 and len(nom["X"]) >= nc+2000+N_CALLS and
            all(np.array_equal(crn[k],nom[k][:nc]) for k in ("X","Y1"))):
        raise ValueError("unverified CRN prefix or inadequate independent pool")
    rows = np.column_stack([nom["X"],nom["Y1"]])
    if not np.isfinite(rows).all() or len(np.unique(rows,axis=0)) != len(rows):
        raise ValueError("repeated or invalid nominal record")
    scale = np.maximum(np.std(rows[nc:nc+2000,6:].astype(float),axis=0,ddof=1),1e-6)
    return scale, slice(nc+2000,None)


def compute_strict_nonasymp_crn(B: float = 0.376, delta_crn: float = 0.005) -> dict:
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    d_crn = np.load(BASE / "prod_data/nom_monash_crn_jes25.npz")
    sd_y, _ = split_calibration(d_nom,d_crn)
    Y1_c = d_crn["Y1"].astype(np.float64)
    Yj_c = d_crn["Y1_jes"].astype(np.float64)

    diff_w = (Yj_c - Y1_c) / sd_y[None, :]
    norms = np.linalg.norm(diff_w, axis=1)
    D = norms ** 2
    n_c = len(D)

    # Fixed truncation threshold. Exceedances pay the full oscillation of g.
    D_max = 0.50
    N_max = float(np.sqrt(D_max))
    c0_D = 0.01  # a priori deterministic centering constant ~ (2.5% JES scaled)^2
    c0_N = 0.08  # a priori deterministic centering constant ~ 2.5% JES scaled norm
    M_UD = (D_max - c0_D) ** 2
    M_UN = (N_max - c0_N) ** 2

    if not np.isfinite(D).all() or not 0<delta_crn<0.025 or B<0:
        raise ValueError("invalid calibration sample")
    raw_D = D.copy()
    bad = D>D_max
    failures = int(bad.sum())
    # Four moment bounds and one tail bound share the 2*delta_crn allowance.
    tail_delta = 2*delta_crn/5
    p0 = 1. if failures==n_c else float(sp_beta.isf(tail_delta,failures+1,n_c-failures))
    exception_hi = min(1.,float(p0+B*np.sqrt(p0)))
    D = np.where(bad,0.,D)
    norms = np.sqrt(D)
    UD = (D - c0_D) ** 2
    UN = (norms - c0_N) ** 2
    d1 = d2 = tail_delta

    # 1. Closed-form Maurer-Pontil Empirical-Bernstein (100% strictly non-asymptotic)
    muD_eb = maurer_pontil_eb_ucb(D, D_max, d1)
    vD_eb = maurer_pontil_eb_ucb(UD, M_UD, d2)
    eps2_eb = float(np.sqrt(muD_eb + B * np.sqrt(vD_eb)))

    muN_eb = maurer_pontil_eb_ucb(norms, N_max, d1)
    vN_eb = maurer_pontil_eb_ucb(UN, M_UN, d2)
    eps1_eb = float(muN_eb + B * np.sqrt(vN_eb))

    # 2. Exact Predictable-Betting Supermartingale UCB (100% strictly non-asymptotic, same Theorem 4 math!)
    muD_bet = predictable_betting_ucb(D, D_max, d1, seed=2026)
    vD_bet = predictable_betting_ucb(UD, M_UD, d2, seed=2027)
    eps2_bet = float(np.sqrt(muD_bet + B * np.sqrt(vD_bet)))

    muN_bet = predictable_betting_ucb(norms, N_max, d1, seed=2028)
    vN_bet = predictable_betting_ucb(UN, M_UN, d2, seed=2029)
    eps1_bet = float(muN_bet + B * np.sqrt(vN_bet))

    out = {
        "n_crn": n_c,
        "B": B,
        "delta_crn": delta_crn,
        "D_max_cap": D_max,
        "D_obs_max": float(np.max(raw_D)),
        "N_obs_max": float(np.sqrt(raw_D.max())),
        "n_exception": failures, "exception_hi": exception_hi,
        "n_scale":2000, "alpha_calibration":2*delta_crn,
        "scope":"good-pair radii plus oscillation on exceptions, betting used for CI",
        "mean_D_emp": float(np.mean(D)),
        "sd_D_emp": float(np.std(D, ddof=1)),
        "eps2_P0_raw": float(np.sqrt(np.mean(raw_D))),
        "eps2_P_raw_plugin": float(np.sqrt(np.mean(raw_D) + B * np.std(raw_D, ddof=1))),
        "eps2_P_prev_3SE": 0.11015653795539249,
        "maurer_pontil_EB": {
            "muD_ucb": muD_eb,
            "sdD_ucb": float(np.sqrt(vD_eb)),
            "eps2_P_cert": eps2_eb,
            "eps1_P_cert": eps1_eb,
        },
        "exact_betting_supermartingale": {
            "muD_ucb": muD_bet,
            "sdD_ucb": float(np.sqrt(vD_bet)),
            "eps2_P_cert": eps2_bet,
            "eps1_P_cert": eps1_bet,
        },
    }
    print(
        f"[CLOSURE A — Conditional finite-sample CRN Transfer (n={n_c}, delta={delta_crn}, D_max={D_max}, obs_max={out['D_obs_max']:.4f})]\n"
        f"  Raw plug-in (P0 -> P)           : eps2_P = {out['eps2_P_raw_plugin']:.4f}\n"
        f"  Previous 3-SE heuristic         : eps2_P = {out['eps2_P_prev_3SE']:.4f}\n"
        f"  Maurer-Pontil EB (closed-form)  : eps2_P = {eps2_eb:.4f}, eps1_P = {eps1_eb:.4f} (muD_ucb={muD_eb:.5f}, sdD_ucb={np.sqrt(vD_eb):.5f})\n"
        f"  Exact Betting UCB (Thm 4 math!) : eps2_P = {eps2_bet:.4f}, eps1_P = {eps1_bet:.4f} (muD_ucb={muD_bet:.5f}, sdD_ucb={np.sqrt(vD_bet):.5f})",
        flush=True,
    )
    return out


_G = {}


def _init_r5(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(payload)


def _run_r5_trial(job):
    tr, B, eps1, eps2, alpha_pw = job
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    Y_obs_pool, sd_y = _G["Y_obs_pool"], _G["sd_y"]
    rname = "R5_strict_P0_to_P_CRN"
    rng = np.random.default_rng(30000 + 173 * tr + (sum(ord(c) for c in rname) % 997))
    p_nom = rng.permutation(len(X_nom))
    p_obs = rng.permutation(len(Y_obs_pool))
    idx32, idx16, idxQ = p_nom[:N_CALLS], p_nom[:M_PAIR], p_obs[:N_OBS]
    X16, Y1_16, Y2_16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
    X32, Y32 = X_nom[idx32], Y1_nom[idx32]
    Yq = Y_obs_pool[idxQ]

    h16 = np.clip(X16[:, 0], 0.0, M_CAP) / M_CAP
    h32 = np.clip(X32[:, 0], 0.0, M_CAP) / M_CAP
    nt2, nt1, nqt = M_PAIR // 4, N_CALLS // 4, N_OBS // 4

    fam = C2FlatAdditiveSpline.create(Y1_16[:nt2], sd_y=sd_y)
    A1_t2, A1d1_t2, A1d2_t2 = fam.design_mats(Y1_16[:nt2], True)
    A2_t2, _, _ = fam.design_mats(Y2_16[:nt2], False)
    A1_c2, _, _ = fam.design_mats(Y1_16[nt2:], False)
    A2_c2, _, _ = fam.design_mats(Y2_16[nt2:], False)
    Aq_t, Aqd1_t, _ = fam.design_mats(Yq[:nqt], True)
    Aq_c, Aqd1_c, _ = fam.design_mats(Yq[nqt:], True)

    gc2 = fam.precompute_training_gram_k2(A1_t2, A2_t2, A1d1_t2, A1d2_t2)
    br2 = fam.fit_paired_bridge(h16[:nt2], A1_t2, A2_t2, Aq_t, Aqd1_t, gc2, B, eps1, eps2, "auto", M_PAIR - nt2, N_OBS - nqt, alpha_pw)
    gq_t2, gsq_t2 = fam.eval_val_and_grad_sq(Aq_t, Aqd1_t, br2["w"])
    gq_c2, gsq_c2 = fam.eval_val_and_grad_sq(Aq_c, Aqd1_c, br2["w"])
    c2 = certify_unified_k2(
        "chi2_zeroslack", X16[nt2:], h16[nt2:], A1_c2 @ br2["w"], A2_c2 @ br2["w"], gq_c2, gsq_c2,
        X16[:nt2], h16[:nt2], A1_t2 @ br2["w"], A2_t2 @ br2["w"], gq_t2, gsq_t2,
        br2["g_range"], br2["L_g"], br2["beta_g"], B, eps1, eps2, transport_mode=br2["mode"],
        alphas=(alpha_pw,), h_bounds=(0.0, 1.0),
    )[alpha_pw]

    A1_t1, A1d1_t1, A1d2_t1 = fam.design_mats(Y32[:nt1], True)
    A1_c1, _, _ = fam.design_mats(Y32[nt1:], False)
    gc1 = fam.precompute_training_gram_k1(A1_t1, A1d1_t1, A1d2_t1)
    br1 = fam.fit_s1_bridge(h32[:nt1], A1_t1, Aq_t, Aqd1_t, gc1, B, eps1, eps2, "auto", N_CALLS - nt1, N_OBS - nqt, alpha_pw)
    gq_t1, gsq_t1 = fam.eval_val_and_grad_sq(Aq_t, Aqd1_t, br1["w"])
    gq_c1, gsq_c1 = fam.eval_val_and_grad_sq(Aq_c, Aqd1_c, br1["w"])
    c1 = certify_archival_s1_coupled(
        "chi2_zeroslack", h32[nt1:], A1_c1 @ br1["w"], gq_c1, gsq_c1,
        h32[:nt1], A1_t1 @ br1["w"], gq_t1, gsq_t1,
        br1["g_range"], br1["L_g"], br1["beta_g"], B, eps1, eps2, transport_mode=br1["mode"],
        alphas=(alpha_pw,), h_bounds=(0.0, 1.0),
    )[alpha_pw]

    t_true = float(np.mean(np.clip(_G["X_obs_pool"][:, 0], 0.0, M_CAP)))
    pad2 = _G["exception_hi"]*(br2["g_range"][1]-br2["g_range"][0])
    lo2, hi2 = max(0., c2["lo"]-pad2)*M_CAP, min(1., c2["hi"]+pad2)*M_CAP
    pad1 = _G["exception_hi"]*(br1["g_range"][1]-br1["g_range"][0])
    lo1, hi1 = max(0., c1["lo"]-pad1)*M_CAP, min(1., c1["hi"]+pad1)*M_CAP
    return {
        "tr": tr,
        "truth": t_true, "lo_k1": lo1, "hi_k1": hi1, "lo_k2": lo2, "hi_k2": hi2,
        "w_k2": hi2 - lo2,
        "w_k1": hi1 - lo1,
        "cov_k2": int(lo2 <= t_true <= hi2),
        "cov_k1": int(lo1 <= t_true <= hi1),
    }


def run_r5_20tr_nonasymp(crn_res: dict) -> dict:
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    d_r5 = np.load(BASE / "prod_data/obs_herwig7_jes25.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(np.float64), d_nom["Y1"].astype(np.float64), d_nom["Y2"].astype(np.float64)
    with np.load(BASE / "prod_data/nom_monash_crn_jes25.npz") as crn:
        sd_y, blind = split_calibration(d_nom,crn)
    X_nom,Y1_nom,Y2_nom = X_nom[blind], Y1_nom[blind], Y2_nom[blind]

    B = crn_res["B"]
    eps1 = crn_res["exact_betting_supermartingale"]["eps1_P_cert"]
    eps2 = crn_res["exact_betting_supermartingale"]["eps2_P_cert"]
    alpha_pw = 0.05 - 2.0 * crn_res["delta_crn"]  # exact 0.04 budget split (delta_bet + delta_crn = 0.025 per side)

    payload = {
        "exception_hi": crn_res["exception_hi"],
        "X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y,
        "Y_obs_pool": d_r5["Y"].astype(np.float64), "X_obs_pool": d_r5["X"].astype(np.float64),
    }
    jobs = [(tr, B, eps1, eps2, alpha_pw) for tr in range(20)]
    with ProcessPoolExecutor(max_workers=20, initializer=_init_r5, initargs=(payload,)) as ex:
        res = list(ex.map(_run_r5_trial, jobs))

    w1 = np.array([r["w_k1"] for r in res])
    w2 = np.array([r["w_k2"] for r in res])
    diff = w1 - w2
    dm = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    t_crit = float(sp_t.ppf(0.975, df=len(diff) - 1))
    wins = int(np.sum(diff > 0))
    cov2 = int(sum(r["cov_k2"] for r in res))
    cov1 = int(sum(r["cov_k1"] for r in res))
    out = {
        "eps1_bet": eps1,
        "eps2_bet": eps2,
        "alpha_pw_bet": alpha_pw,
        "mean_k1_GeV": float(w1.mean()),
        "mean_k2_GeV": float(w2.mean()),
        "diff_mean_GeV": dm,
        "diff_se_GeV": se,
        "diff_ci95_GeV": [dm - t_crit * se, dm + t_crit * se],
        "rel_gain_pct": 100.0 * dm / float(w1.mean()),
        "wins_of_20": wins,
        "endpoints": {k: make_series(res,k) for k in ("k1","k2")},
        "cov_k2_of_20": count_hits(make_series(res,"k2"),width=w2.mean()),
        "cov_k1_of_20": count_hits(make_series(res,"k1"),width=w1.mean()),
    }
    print(
        f"  [R5 20-trial Strictly Non-Asymptotic Betting CRN (eps2={eps2:.4f})]: "
        f"k1={out['mean_k1_GeV']:.2f} -> k2={out['mean_k2_GeV']:.2f} GeV | "
        f"diff={dm:+.3f} +/- {se:.3f} GeV (95% CI [{dm-t_crit*se:+.2f}, {dm+t_crit*se:+.2f}]) | "
        f"rel={out['rel_gain_pct']:+.1f}% | wins={wins}/20 | cov k2={cov2}/20 k1={cov1}/20",
        flush=True,
    )
    return out


# =============================================================================
# CLOSURE B: Real C++ 12,000 k=2 Pairs With Microscopic-Sensitive Detector Features
# =============================================================================
def _extract_15d_from_root(root_path: str):
    """Extract 6D GenJet truth + 15D microscopic-composition-sensitive Reco Jet observables
    directly from real C++ Delphes 3.5.1 CMS ROOT output!
    """
    import uproot
    t = uproot.open(root_path)["Delphes"]
    # GenJet 6D
    gpt = t["GenJet/GenJet.PT"].array(library="np")
    gmass = t["GenJet/GenJet.Mass"].array(library="np")
    geta = t["GenJet/GenJet.Eta"].array(library="np")
    gtau = t["GenJet/GenJet.Tau[5]"].array(library="np")
    gnch = t["GenJet/GenJet.NCharged"].array(library="np")
    gnneu = t["GenJet/GenJet.NNeutrals"].array(library="np")
    gsd = t["GenJet/GenJet.SoftDroppedP4[5]"].array(library="np")

    # Reco Jet extended branches
    jpt = t["Jet/Jet.PT"].array(library="np")
    jmass = t["Jet/Jet.Mass"].array(library="np")
    jeta = t["Jet/Jet.Eta"].array(library="np")
    jphi = t["Jet/Jet.Phi"].array(library="np")
    jtau = t["Jet/Jet.Tau[5]"].array(library="np")
    jnch = t["Jet/Jet.NCharged"].array(library="np")
    jnneu = t["Jet/Jet.NNeutrals"].array(library="np")
    jehad = t["Jet/Jet.EhadOverEem"].array(library="np")
    jdeta = t["Jet/Jet.DeltaEta"].array(library="np")
    jdphi = t["Jet/Jet.DeltaPhi"].array(library="np")
    jsd = t["Jet/Jet.SoftDroppedP4[5]"].array(library="np")

    # Tracks, EFlowPhotons, EFlowNeutralHadrons, MissingET
    t_pt = t["Track/Track.PT"].array(library="np")
    t_eta = t["Track/Track.Eta"].array(library="np")
    t_phi = t["Track/Track.Phi"].array(library="np")

    ph_et = t["EFlowPhoton/EFlowPhoton.ET"].array(library="np")
    ph_eta = t["EFlowPhoton/EFlowPhoton.Eta"].array(library="np")
    ph_phi = t["EFlowPhoton/EFlowPhoton.Phi"].array(library="np")

    nh_et = t["EFlowNeutralHadron/EFlowNeutralHadron.ET"].array(library="np")
    nh_eta = t["EFlowNeutralHadron/EFlowNeutralHadron.Eta"].array(library="np")
    nh_phi = t["EFlowNeutralHadron/EFlowNeutralHadron.Phi"].array(library="np")

    met_v = t["MissingET/MissingET.MET"].array(library="np")
    met_phi = t["MissingET/MissingET.Phi"].array(library="np")

    n_ev = len(gpt)
    kept = np.zeros(n_ev, dtype=bool)
    X6 = np.zeros((n_ev, 6), dtype=np.float32)
    Y15 = np.zeros((n_ev, 15), dtype=np.float32)

    def _msd(p4):
        fp = p4.member("fP")
        e = float(p4.member("fE"))
        px, py, pz = float(fp.member("fX")), float(fp.member("fY")), float(fp.member("fZ"))
        return float(np.sqrt(max(e * e - px * px - py * py - pz * pz, 0.0)))

    for i in range(n_ev):
        if len(gpt[i]) == 0 or len(jpt[i]) == 0:
            continue
        kept[i] = True
        # GenJet 6D
        gt1, gt2 = float(gtau[i][0][0]), float(gtau[i][0][1])
        X6[i, 0] = max(float(gmass[i][0]), 0.0)
        X6[i, 1] = float(gpt[i][0])
        X6[i, 2] = float(np.clip(gt2 / max(gt1, 1e-6), 0.0, 1.5))
        X6[i, 3] = _msd(gsd[i][0][0])
        X6[i, 4] = float(gnch[i][0]) + float(gnneu[i][0])
        X6[i, 5] = abs(float(geta[i][0]))

        # Reco Jet baseline 6D (indices 0..5)
        jt1, jt2 = float(jtau[i][0][0]), float(jtau[i][0][1])
        pt0 = max(float(jpt[i][0]), 1.0)
        eta0 = float(jeta[i][0])
        phi0 = float(jphi[i][0])
        nch0 = float(jnch[i][0])
        nneu0 = float(jnneu[i][0])
        ntot0 = max(nch0 + nneu0, 1.0)

        Y15[i, 0] = max(float(jmass[i][0]), 0.0)
        Y15[i, 1] = pt0
        Y15[i, 2] = float(np.clip(jt2 / max(jt1, 1e-6), 0.0, 1.5))
        Y15[i, 3] = _msd(jsd[i][0][0])
        Y15[i, 4] = ntot0
        Y15[i, 5] = abs(eta0)

        # +9 Microscopic-composition-sensitive CMS detector observables (indices 6..14)
        # 6: charged constituent multiplicity fraction
        Y15[i, 6] = nch0 / ntot0
        # 7: log(1 + HCAL/ECAL energy ratio)
        Y15[i, 7] = float(np.log1p(np.clip(float(jehad[i][0]), 0.0, 50.0)))
        # 8: jet angular width sqrt(DeltaEta^2 + DeltaPhi^2)
        Y15[i, 8] = float(np.hypot(float(jdeta[i][0]), float(jdphi[i][0])))
        # 9: MET projected along leading jet (directly probes invisible neutrinos in jet!)
        mv = float(met_v[i][0]) if len(met_v[i]) > 0 else 0.0
        mp = float(met_phi[i][0]) if len(met_phi[i]) > 0 else 0.0
        dphi_m = (mp - phi0 + np.pi) % (2.0 * np.pi) - np.pi
        Y15[i, 9] = mv * float(np.cos(dphi_m))

        # 10 & 11: Silicon tracker jet mass m_track & charged-track pT fraction (dR < 0.8)
        tr_pt = t_pt[i]
        if len(tr_pt) > 0:
            de = t_eta[i] - eta0
            dp = (t_phi[i] - phi0 + np.pi) % (2.0 * np.pi) - np.pi
            m_in = (de * de + dp * dp) < 0.64
            if np.any(m_in):
                pts = tr_pt[m_in].astype(np.float64)
                etas = t_eta[i][m_in].astype(np.float64)
                phis = t_phi[i][m_in].astype(np.float64)
                px = np.sum(pts * np.cos(phis))
                py = np.sum(pts * np.sin(phis))
                pz = np.sum(pts * np.sinh(etas))
                # pion mass 0.1396 GeV for charged tracks
                ee = np.sum(np.sqrt((pts * np.cosh(etas)) ** 2 + 0.1396 ** 2))
                m_tr = float(np.sqrt(max(ee * ee - px * px - py * py - pz * pz, 0.0)))
                pt_tr = float(np.hypot(px, py))
            else:
                m_tr, pt_tr = 0.0, 0.0
        else:
            m_tr, pt_tr = 0.0, 0.0
        Y15[i, 10] = m_tr
        Y15[i, 11] = float(np.clip(pt_tr / pt0, 0.0, 2.5))

        # 12: ECAL EFlowPhoton energy fraction (dR < 0.8)
        if len(ph_et[i]) > 0:
            de = ph_eta[i] - eta0
            dp = (ph_phi[i] - phi0 + np.pi) % (2.0 * np.pi) - np.pi
            m_in = (de * de + dp * dp) < 0.64
            f_ph = float(np.sum(ph_et[i][m_in])) / pt0 if np.any(m_in) else 0.0
        else:
            f_ph = 0.0
        Y15[i, 12] = float(np.clip(f_ph, 0.0, 2.5))

        # 13: HCAL EFlowNeutralHadron energy fraction (dR < 0.8)
        if len(nh_et[i]) > 0:
            de = nh_eta[i] - eta0
            dp = (nh_phi[i] - phi0 + np.pi) % (2.0 * np.pi) - np.pi
            m_in = (de * de + dp * dp) < 0.64
            f_nh = float(np.sum(nh_et[i][m_in])) / pt0 if np.any(m_in) else 0.0
        else:
            f_nh = 0.0
        Y15[i, 13] = float(np.clip(f_nh, 0.0, 2.5))

        # 14: Total MET magnitude
        Y15[i, 14] = mv

    return kept, X6, Y15


def _produce_micro_shard(s: int):
    wdir = BASE / f"micro_tmp/sh_{s:02d}"
    wdir.mkdir(parents=True, exist_ok=True)
    py_seed = 500001 + s
    d1_seed = 600001 + s
    d2_seed = 700001 + s

    hepmc = wdir / "ev.hepmc"
    r1 = wdir / "d1.root"
    r2 = wdir / "d2.root"
    c1 = wdir / "c1.tcl"
    c2 = wdir / "c2.tcl"
    card_src = (BASE / "card_cms_micro.tcl").read_text(encoding="utf-8")
    c1.write_text(f"set RandomSeed {d1_seed}\n\n" + card_src, encoding="utf-8")
    c2.write_text(f"set RandomSeed {d2_seed}\n\n" + card_src, encoding="utf-8")

    subprocess.run([str(BASE / "gen_zjets_hepmc"), "monash", "500", str(py_seed), str(hepmc)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["DelphesHepMC2", str(c1), str(r1), str(hepmc)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["DelphesHepMC2", str(c2), str(r2), str(hepmc)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    k1, X1, Y1 = _extract_15d_from_root(str(r1))
    k2, X2, Y2 = _extract_15d_from_root(str(r2))
    mask = k1 & k2
    if not (float(np.max(np.abs(X1[mask] - X2[mask]))) < 0.0001):
        raise ValueError('invariant violated: float(np.max(np.abs(X1[mask] - X2[mask]))) < 0.0001')

    # Clean up bulky hepmc & root files immediately
    for p in (hepmc, r1, r2, c1, c2):
        p.unlink(missing_ok=True)
    return X1[mask], Y1[mask], Y2[mask]


def produce_12k_micro_k2() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz_path = BASE / "prod_data/nom_monash_k2_micro15d.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        return d["X"].astype(np.float64), d["Y1"].astype(np.float64), d["Y2"].astype(np.float64)

    # Create card_cms_micro.tcl adding Track, EFlowPhoton, EFlowNeutralHadron, MissingET
    base_card = (BASE / "card_cms_prod.tcl").read_text(encoding="utf-8")
    extra_branches = (
        "  add Branch JetEnergyScale/jets Jet Jet\n"
        "  add Branch TrackMerger/tracks Track Track\n"
        "  add Branch ECal/eflowPhotons EFlowPhoton Tower\n"
        "  add Branch HCal/eflowNeutralHadrons EFlowNeutralHadron Tower\n"
        "  add Branch MissingET/momentum MissingET MissingET"
    )
    micro_card = base_card.replace("  add Branch JetEnergyScale/jets Jet Jet", extra_branches)
    (BASE / "card_cms_micro.tcl").write_text(micro_card, encoding="utf-8")

    t0 = time.time()
    print("[CLOSURE B] Generating 24 shards x 500 = 12,000 real C++ k=2 pairs with 15D micro-sensitive CMS branches...", flush=True)
    with ProcessPoolExecutor(max_workers=24) as ex:
        shards = list(ex.map(_produce_micro_shard, range(24)))
    X = np.vstack([a for a, _, _ in shards])
    Y1 = np.vstack([b for _, b, _ in shards])
    Y2 = np.vstack([c for _, _, c in shards])
    np.savez_compressed(npz_path, X=X, Y1=Y1, Y2=Y2)
    print(f"[CLOSURE B] Produced {len(X)} real C++ 15D k=2 pairs in {time.time()-t0:.1f}s -> {npz_path}", flush=True)
    return X.astype(np.float64), Y1.astype(np.float64), Y2.astype(np.float64)


def eval_feature_set_floor(X_all, Y1_all, Y2_all, feat_idx: list[int], tag: str, B_val: float = 0.465) -> dict:
    """Strictly held-out (6k fit+val / 6k audit) Landweber-GBDT + Nystrom RBF oracle residual floor
    and constructive Witness B gap for a given subset of detector observables!
    """
    n = len(X_all)
    rng = np.random.default_rng(20261217)
    perm = rng.permutation(n)
    n_f, n_tr = 4000, 6000
    i_f, i_v, i_te = perm[:n_f], perm[n_f:n_tr], perm[n_tr:]

    X_tr, X_te = X_all[perm[:n_tr]], X_all[i_te]
    Y1_f, Y2_f = Y1_all[i_f][:, feat_idx], Y2_all[i_f][:, feat_idx]
    Y1_v, Y2_v = Y1_all[i_v][:, feat_idx], Y2_all[i_v][:, feat_idx]
    Y1_tr, Y2_tr = Y1_all[perm[:n_tr]][:, feat_idx], Y2_all[perm[:n_tr]][:, feat_idx]
    Y1_te, Y2_te = Y1_all[i_te][:, feat_idx], Y2_all[i_te][:, feat_idx]

    h_f = np.clip(X_all[i_f, 0], 0.0, M_CAP)
    h_v = np.clip(X_all[i_v, 0], 0.0, M_CAP)
    h_tr = np.clip(X_tr[:, 0], 0.0, M_CAP)
    h_te = np.clip(X_te[:, 0], 0.0, M_CAP)

    def psd_sd(r1, r2):
        mu = 0.5 * float(np.mean(r1 + r2))
        vh = max(0.0, float(np.mean((r1 - mu) * (r2 - mu))))
        vj = 0.5 * float(np.mean((r1 - r2) ** 2))
        return float(np.sqrt(vh)), float(np.sqrt(vj))

    # 1. Nonlinear Landweber-GBDT Deconvolution (handles 6D, 10D, 15D natively & cleanly!)
    Y_cat = np.vstack([Y1_f, Y2_f])
    g1_f = np.full(len(h_f), float(np.mean(h_f)))
    g2_f = g1_f.copy()
    g1_v = np.full(len(h_v), float(np.mean(h_f)))
    g2_v = g1_v.copy()
    g1_te = np.full(len(h_te), float(np.mean(h_f)))
    g2_te = g1_te.copy()

    best_sd, best_it = np.inf, 0
    best_te = (g1_te.copy(), g2_te.copy())
    best_tr = (np.concatenate([g1_f, g1_v]), np.concatenate([g2_f, g2_v]))
    for it in range(1, 16):
        reg = HistGradientBoostingRegressor(
            max_iter=70, max_depth=5, min_samples_leaf=30, l2_regularization=2.0,
            learning_rate=0.07, random_state=300 + it,
        )
        reg.fit(Y_cat, np.concatenate([h_f - g2_f, h_f - g1_f]))
        g1_f = g1_f + 0.45 * reg.predict(Y1_f)
        g2_f = g2_f + 0.45 * reg.predict(Y2_f)
        g1_v = g1_v + 0.45 * reg.predict(Y1_v)
        g2_v = g2_v + 0.45 * reg.predict(Y2_v)
        g1_te = g1_te + 0.45 * reg.predict(Y1_te)
        g2_te = g2_te + 0.45 * reg.predict(Y2_te)
        sd_h, sd_j = psd_sd(h_v - g1_v, h_v - g2_v)
        if sd_h < best_sd and sd_j < 3.5 * float(np.std(h_v)):
            best_sd, best_it = sd_h, it
            best_te = (g1_te.copy(), g2_te.copy())
            best_tr = (np.concatenate([g1_f, g1_v]), np.concatenate([g2_f, g2_v]))

    ge1, ge2 = best_te
    gt1, gt2 = best_tr
    sd_hep, sd_jit = psd_sd(h_te - ge1, h_te - ge2)

    # 3-way decomposition (Macro6D vs MicroHepMC)
    reg_x = HistGradientBoostingRegressor(
        max_iter=250, max_depth=6, min_samples_leaf=20, l2_regularization=0.2, learning_rate=0.05, random_state=77
    )
    reg_x.fit(X_tr, 0.5 * (gt1 + gt2))
    m6d_te = reg_x.predict(X_te)
    sd_macro = float(np.std(h_te - m6d_te, ddof=1))
    d1, d2 = ge1 - m6d_te, ge2 - m6d_te
    md = 0.5 * float(np.mean(d1 + d2))
    sd_micro = float(np.sqrt(max(0.0, float(np.mean((d1 - md) * (d2 - md))))))

    # Constructive Witness B gap at B=0.465 (debiased against linear Y_feat on Train)
    d_dim = len(feat_idx)
    Y1_lt = np.hstack([np.ones((len(h_tr), 1)), Y1_tr])
    Y2_lt = np.hstack([np.ones((len(h_tr), 1)), Y2_tr])
    H_lt = 0.5 * (Y1_lt.T @ Y2_lt + Y2_lt.T @ Y1_lt) / len(h_tr) + 1e-4 * np.eye(d_dim + 1)
    r1_rw, r2_rw = h_tr - gt1, h_tr - gt2
    b_lt = np.linalg.solve(H_lt, 0.5 * (Y2_lt.T @ r1_rw + Y1_lt.T @ r2_rw) / len(h_tr))
    r1_tr = r1_rw - (Y1_lt @ b_lt)
    mu_r, sd_r = float(np.mean(r1_tr)), max(float(np.std(r1_tr, ddof=1)), 1e-12)
    Y1_le = np.hstack([np.ones((len(h_te), 1)), Y1_te])
    Y2_le = np.hstack([np.ones((len(h_te), 1)), Y2_te])
    z1 = np.clip((h_te - ge1 - (Y1_le @ b_lt) - mu_r) / sd_r, -3.5, 3.5)
    z2 = np.clip((h_te - ge2 - (Y2_le @ b_lt) - mu_r) / sd_r, -3.5, 3.5)

    def _mk(cv, sgn):
        a1, a2 = sgn * cv * z1, sgn * cv * z2
        sh = float(max(np.max(a1), np.max(a2)))
        e1, e2 = np.exp(a1 - sh), np.exp(a2 - sh)
        nm = 0.5 * (float(np.mean(e1)) + float(np.mean(e2)))
        return e1 / nm, e2 / nm

    res = minimize_scalar(
        lambda cv: (max(
            np.sqrt(max(0.0, np.mean((_mk(cv, 1.0)[0] - 1.0) * (_mk(cv, 1.0)[1] - 1.0)))),
            np.sqrt(max(0.0, np.mean((_mk(cv, -1.0)[0] - 1.0) * (_mk(cv, -1.0)[1] - 1.0)))),
        ) - B_val) ** 2,
        bounds=(0.0, 1.8), method="bounded",
    )
    wp1, wp2 = _mk(float(res.x), +1.0)
    wm1, wm2 = _mk(float(res.x), -1.0)
    gap = float(np.mean((wp1 - wm1) * h_te))

    # Classifier AUC check on untouched Draw Y2 (disjoint base events)
    rng_c = np.random.default_rng(888)
    pm = rng_c.permutation(len(Y2_te))
    ia, ib = pm[: len(pm) // 2], pm[len(pm) // 2 :]
    Qp_tr = Y2_te[rng_c.choice(ia, size=3000, replace=True, p=wp1[ia] / np.sum(wp1[ia]))]
    Qm_tr = Y2_te[rng_c.choice(ia, size=3000, replace=True, p=wm1[ia] / np.sum(wm1[ia]))]
    Qp_va = Y2_te[rng_c.choice(ib, size=3000, replace=True, p=wp1[ib] / np.sum(wp1[ib]))]
    Qm_va = Y2_te[rng_c.choice(ib, size=3000, replace=True, p=wm1[ib] / np.sum(wm1[ib]))]
    clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.05, random_state=42)
    clf.fit(np.vstack([Qp_tr, Qm_tr]), np.concatenate([np.ones(3000), np.zeros(3000)]))
    auc = float(roc_auc_score(np.concatenate([np.ones(3000), np.zeros(3000)]),
                              clf.predict_proba(np.vstack([Qp_va, Qm_va]))[:, 1]))

    print(
        f"  [{tag:28s} (d={d_dim:2d})]: SD_HepMC={sd_hep:.3f} GeV "
        f"[macro6D={sd_macro:.3f}, microHep={sd_micro:.3f}, jitter={sd_jit:.3f}] | "
        f"OracleFloor(B={B_val})={2*B_val*sd_hep:.2f} GeV | WitnessB_gap={gap:.2f} GeV (AUC={auc:.4f})",
        flush=True,
    )
    return {
        "tag": tag,
        "n_features": d_dim,
        "best_iter": best_it,
        "sd_hepmc_GeV": sd_hep,
        "sd_macro6D_GeV": sd_macro,
        "sd_microHepMC_GeV": sd_micro,
        "sd_jitter_GeV": sd_jit,
        "oracle_floor_B0376_GeV": 2.0 * 0.376 * sd_hep,
        "oracle_floor_B0465_GeV": 2.0 * 0.465 * sd_hep,
        "witness_B_gap_B0465_GeV": gap,
        "witness_B_GBDT_AUC": auc,
    }


def main():
    t0 = time.time()
    crn_res = compute_strict_nonasymp_crn(B=0.376, delta_crn=0.005)
    r5_20tr = run_r5_20tr_nonasymp(crn_res)

    X_m, Y1_m, Y2_m = produce_12k_micro_k2()
    print(f"\n[CLOSURE B — Held-out 6k/6k Feature Expansion Audit on {len(X_m)} Real C++ CMS k=2 Pairs]", flush=True)
    f6 = eval_feature_set_floor(X_m, Y1_m, Y2_m, list(range(6)), "Baseline_6D_Jet", B_val=0.465)
    f10 = eval_feature_set_floor(X_m, Y1_m, Y2_m, list(range(10)), "10D_Plus_fCh_EhadEem_Width_MET", B_val=0.465)
    f15 = eval_feature_set_floor(X_m, Y1_m, Y2_m, list(range(15)), "15D_Full_Track_PF_MET", B_val=0.465)

    rel_sd_drop = 100.0 * (f6["sd_hepmc_GeV"] - f15["sd_hepmc_GeV"]) / f6["sd_hepmc_GeV"]
    rel_micro_var_drop = 100.0 * (f6["sd_microHepMC_GeV"] ** 2 - f15["sd_microHepMC_GeV"] ** 2) / (f6["sd_microHepMC_GeV"] ** 2)
    rel_gap_drop = 100.0 * (f6["witness_B_gap_B0465_GeV"] - f15["witness_B_gap_B0465_GeV"]) / f6["witness_B_gap_B0465_GeV"]
    print(
        f"  ==> 6D -> 15D Micro-Feature Expansion Gain: "
        f"SD_HepMC {f6['sd_hepmc_GeV']:.2f} -> {f15['sd_hepmc_GeV']:.2f} GeV ({-rel_sd_drop:+.1f}%), "
        f"MicroHepMC Var {-rel_micro_var_drop:+.1f}%, "
        f"Witness B Gap {f6['witness_B_gap_B0465_GeV']:.2f} -> {f15['witness_B_gap_B0465_GeV']:.2f} GeV ({-rel_gap_drop:+.1f}%)!",
        flush=True,
    )

    out = {
        "closure_A_nonasymp_crn": crn_res,
        "closure_A_r5_20tr_nonasymp_bet": r5_20tr,
        "closure_B_micro_features_12k": {
            "n_pairs": len(X_m),
            "feature_names_15d": [
                "Mass", "PT", "Tau21", "SoftDropMass", "NConst", "AbsEta",
                "f_ch", "log_EhadOverEem", "jet_width", "MET_along_jet",
                "m_track", "f_pT_track", "f_E_photon", "f_E_nhad", "MET_mag",
            ],
            "baseline_6D": f6,
            "mid_10D": f10,
            "full_15D": f15,
            "rel_sd_drop_pct": rel_sd_drop,
            "rel_micro_var_drop_pct": rel_micro_var_drop,
            "rel_witness_gap_drop_pct": rel_gap_drop,
        },
        "wall_time_s": time.time() - t0,
    }
    out_path = BASE / "results_real_cpp_k2/real_cpp_final_closures.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSAVED -> {out_path} ({out['wall_time_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
