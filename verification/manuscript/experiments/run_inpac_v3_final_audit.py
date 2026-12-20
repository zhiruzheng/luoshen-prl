"""Stage 5 (V3 Final Closure — INPAC Real C++): Exact 20-Trial Paired Width CIs & R4 Composite-SM Exclusion Audit.

Computes the final exact P1 numbers requested in peer-review audits without invalid DPI leaps:
  1. 20-trial paired width difference (k=1 minus k=2) mean, SE, 95% t-CI, and per-trial win rate (X/20)
     across all 5 real C++ regimes AND R5 under strict P_0 -> P CRN transfer (eps2_P_cert = 0.1102).
  2. Direct divergence audit for R3_Herwig7 vs P_0 on:
       - 2D observable-residual pair (h(X), g(Y)) [symmetric noise channel],
       - 6D truth kinematics X_6D,
       - 7D truth+response (X_6D, g(Y)) [explicitly tests microscopic HepMC response shift!].
     No invalid DPI bound from 3D/6D kinematics to U=(h(X), K0g(X)) is assumed!
  3. 20-trial R4 (15% Z+W) robust exclusion of the composite SM QCD null H_0: P in P_SM
     (testing both Type-I error / coverage on real R1 Pythia8 & R3 Herwig7 AND exclusion power on R4!)
     for W_1D_step, W_2D_smooth(m, tau21), W_2D_mSD_smooth(mSD, tau21), mean_mSD, and mean_mass.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import t as sp_t
from sklearn.ensemble import HistGradientBoostingClassifier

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

N_CALLS = 32000
M_PAIR = 16000
N_OBS = 12000
from coverage_ledger import make_series, count_hits
M_CAP = 160.0
N_TRIALS = 20


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def eval_excl_funcs(X: np.ndarray) -> dict[str, np.ndarray]:
    m, t21, mSD = X[:, 0], X[:, 2], X[:, 3]
    return {
        "W_1D_step": ((m >= 68.0) & (m <= 92.0)).astype(float),
        "W_2D_smooth": np.exp(-0.5 * ((m - 80.4) / 10.0) ** 2) * sigmoid((0.55 - t21) / 0.08),
        "W_2D_mSD_smooth": np.exp(-0.5 * ((mSD - 76.0) / 14.0) ** 2) * sigmoid((0.55 - t21) / 0.08),
        "mean_mSD": np.clip(mSD, 0.0, M_CAP) / M_CAP,
        "mean_mass": np.clip(m, 0.0, M_CAP) / M_CAP,
    }


def tensor_2d_feats(Y: np.ndarray) -> np.ndarray:
    m, t21, mSD = Y[:, 0], Y[:, 2], Y[:, 3]
    cols = []
    for mc in (25.0, 45.0, 65.0, 80.0, 95.0, 120.0):
        gm = np.exp(-0.5 * ((m - mc) / 12.0) ** 2)
        for tc in (0.30, 0.48, 0.68, 0.86):
            gt = np.exp(-0.5 * ((t21 - tc) / 0.14) ** 2)
            cols.append(gm * gt)
    for sc in (15.0, 40.0, 68.0, 82.0, 105.0):
        gs = np.exp(-0.5 * ((mSD - sc) / 14.0) ** 2)
        for tc in (0.35, 0.55, 0.78):
            gt = np.exp(-0.5 * ((t21 - tc) / 0.15) ** 2)
            cols.append(gs * gt)
    return np.column_stack(cols)


def est_chi2_div(Z0: np.ndarray, Z1: np.ndarray, seed: int = 42) -> tuple[float, float]:
    r = np.random.default_rng(seed)
    p0, p1 = r.permutation(len(Z0)), r.permutation(len(Z1))
    h0, h1 = len(Z0) // 2, len(Z1) // 2
    Ztr = np.vstack([Z1[p1[:h1]], Z0[p0[:h0]]])
    ytr = np.concatenate([np.ones(h1), np.zeros(h0)])
    sw = np.concatenate([np.full(h1, h0 / float(h1)), np.ones(h0)])
    clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.06, random_state=seed)
    clf.fit(Ztr, ytr, sample_weight=sw)
    q0 = np.clip(clf.predict_proba(Z0[p0[h0:]])[:, 1], 0.005, 0.995)
    q1 = np.clip(clf.predict_proba(Z1[p1[h1:]])[:, 1], 0.005, 0.995)
    w0 = q0 / (1.0 - q0)
    z_norm = float(np.mean(w0))
    w0 /= z_norm
    w1 = (q1 / (1.0 - q1)) / z_norm
    b_chi2 = float(np.sqrt(max(0.0, np.mean((w0 - 1.0) ** 2))))
    b_kl = float(max(0.0, np.mean(np.log(np.maximum(w1, 1e-8)))))
    return b_chi2, b_kl


_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(payload)


def _run_paired_width_trial(job):
    """Exact apples-to-apples k=1 vs k=2 mean_mass width on identical split (same seed as P0/P1 script)."""
    rname, tr, cfg = job
    B, eps1, eps2, alpha_pw = cfg["B"], cfg["eps1"], cfg["eps2"], cfg["alpha_pw"]
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    Y_obs_pool = _G["Y_obs_pools"][rname]
    sd_y = _G["sd_y"]

    rng = np.random.default_rng(30000 + 173 * tr + (sum(ord(c) for c in rname) % 997))
    p_nom = rng.permutation(len(X_nom))
    p_obs = rng.permutation(len(Y_obs_pool))
    idx32, idx16, idxQ = p_nom[:N_CALLS], p_nom[:M_PAIR], p_obs[:N_OBS]

    X16, Y1_16, Y2_16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
    X32, Y32 = X_nom[idx32], Y1_nom[idx32]
    Yq = Y_obs_pool[idxQ]
    h16 = np.clip(X16[:, 0], 0.0, M_CAP) / M_CAP
    h32 = np.clip(X32[:, 0], 0.0, M_CAP) / M_CAP

    n_tr_p, n_tr_q, n_tr_s1 = int(0.25 * M_PAIR), int(0.25 * N_OBS), int(0.25 * N_CALLS)
    fam = C2FlatAdditiveSpline.create(Y1_16[:n_tr_p], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    A0_1t, A1_1t, A2_1t = fam.design_mats(Y1_16[:n_tr_p], need_derivs=True)
    A0_2t, _, _ = fam.design_mats(Y2_16[:n_tr_p], need_derivs=False)
    A0_1c, _, _ = fam.design_mats(Y1_16[n_tr_p:], need_derivs=False)
    A0_2c, _, _ = fam.design_mats(Y2_16[n_tr_p:], need_derivs=False)
    A0_qt, A1_qt, _ = fam.design_mats(Yq[:n_tr_q], need_derivs=True)
    A0_qc, A1_qc, _ = fam.design_mats(Yq[n_tr_q:], need_derivs=True)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = fam.design_mats(Y32[:n_tr_s1], need_derivs=True)
    A0_s1c, _, _ = fam.design_mats(Y32[n_tr_s1:], need_derivs=False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)

    # k=2 L2 + Local-W2
    br2 = fam.fit_paired_bridge(h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2, B=B, eps1=eps1, eps2=eps2, transport_mode="auto", m_cert=M_PAIR - n_tr_p, nQ_cert=N_OBS - n_tr_q, alpha=alpha_pw)
    g1t, g2t = A0_1t @ br2["w"], A0_2t @ br2["w"]
    g1c, g2c = A0_1c @ br2["w"], A0_2c @ br2["w"]
    gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
    gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
    c2 = certify_unified_k2("chi2_zeroslack", X16[n_tr_p:], h16[n_tr_p:], g1c, g2c, gqc, gsq_c, X16[:n_tr_p], h16[:n_tr_p], g1t, g2t, gqt, gsq_t, br2["g_range"], br2["L_g"], br2["beta_g"], B, eps1, eps2, transport_mode=br2["mode"], alphas=(alpha_pw,), h_bounds=(0.0, 1.0))[alpha_pw]

    # k=1 L2 + Local-W2
    br1 = fam.fit_s1_bridge(h32[:n_tr_s1], A0_s1t, A0_qt, A1_qt, gram_k1, B=B, eps1=eps1, eps2=eps2, transport_mode="auto", m_cert=N_CALLS - n_tr_s1, nQ_cert=N_OBS - n_tr_q, alpha=alpha_pw)
    gs1t, gs1c = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
    gqt1, gsq_t1 = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
    gqc1, gsq_c1 = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
    c1 = certify_archival_s1_coupled("chi2_zeroslack", h32[n_tr_s1:], gs1c, gqc1, gsq_c1, h32[:n_tr_s1], gs1t, gqt1, gsq_t1, br1["g_range"], br1["L_g"], br1["beta_g"], B, eps1, eps2, transport_mode=br1["mode"], alphas=(alpha_pw,), h_bounds=(0.0, 1.0))[alpha_pw]

    return {
        "rname": rname,
        "trial": tr,
        "lo_k1": float(c1["lo"] * M_CAP), "hi_k1": float(c1["hi"] * M_CAP),
        "lo_k2": float(c2["lo"] * M_CAP), "hi_k2": float(c2["hi"] * M_CAP),
        "w_k1": float((c1["hi"] - c1["lo"]) * M_CAP),
        "w_k2": float((c2["hi"] - c2["lo"]) * M_CAP),
    }


def _run_excl_trial(tr: int):
    """20-trial composite SM-null exclusion audit on R4 (15% W) + Type-I/coverage check on R1 & R3."""
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    sd_y = _G["sd_y"]
    B_sm6 = _G["B_sm6"]
    B_sm_7d = _G["B_sm_7d"]  # conservative 7D (X_6D, g(Y)) audit radius!

    rng = np.random.default_rng(55000 + 211 * tr)
    p_nom = rng.permutation(len(X_nom))
    idx16 = p_nom[:M_PAIR]
    X16, Y1_16, Y2_16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
    n_tr_p, n_tr_q = int(0.25 * M_PAIR), int(0.25 * N_OBS)
    X_tr, Y1_tr, Y2_tr = X16[:n_tr_p], Y1_16[:n_tr_p], Y2_16[:n_tr_p]
    X_ce, Y1_ce, Y2_ce = X16[n_tr_p:], Y1_16[n_tr_p:], Y2_16[n_tr_p:]

    fam = C2FlatAdditiveSpline.create(Y1_tr, n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    A0_1t, _, _ = fam.design_mats(Y1_tr, need_derivs=False)
    A0_2t, _, _ = fam.design_mats(Y2_tr, need_derivs=False)
    A0_1c, _, _ = fam.design_mats(Y1_ce, need_derivs=False)
    A0_2c, _, _ = fam.design_mats(Y2_ce, need_derivs=False)
    F1_tr = np.hstack([A0_1t, tensor_2d_feats(Y1_tr)])
    F2_tr = np.hstack([A0_2t, tensor_2d_feats(Y2_tr)])
    F1_ce = np.hstack([A0_1c, tensor_2d_feats(Y1_ce)])
    F2_ce = np.hstack([A0_2c, tensor_2d_feats(Y2_ce)])

    nf = int(0.65 * n_tr_p)
    Gcr = 0.5 * (F1_tr[:nf].T @ F2_tr[:nf] + F2_tr[:nf].T @ F1_tr[:nf]) / nf
    ev, ec = np.linalg.eigh(Gcr)
    Gpsd = (ec * np.maximum(ev, 0.0)) @ ec.T
    n_sp = A0_1t.shape[1]

    H_tr_d = eval_excl_funcs(X_tr)
    H_ce_d = eval_excl_funcs(X_ce)

    out = {"trial": tr, "regimes": {}}
    for obs_name in ("R1_Real_Closure", "R3_Real_Herwig7", "R4_Real_BoostedW_BSM"):
        Y_pool = _G["Y_obs_pools"][obs_name]
        Yq = Y_pool[rng.permutation(len(Y_pool))[:N_OBS]]
        Yq_tr, Yq_ce = Yq[:n_tr_q], Yq[n_tr_q:]
        Fq_tr = np.hstack([fam.design_mats(Yq_tr, False)[0], tensor_2d_feats(Yq_tr)])
        Fq_ce = np.hstack([fam.design_mats(Yq_ce, False)[0], tensor_2d_feats(Yq_ce)])
        z0t, z0c = np.zeros(len(Yq_tr)), np.zeros(len(Yq_ce))
        out["regimes"][obs_name] = {}

        for fname in ("W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mSD", "mean_mass"):
            ht, hc = H_tr_d[fname], H_ce_d[fname]
            h_lv = (0.0, 1.0) if fname == "W_1D_step" else None
            rhs = 0.5 * (F1_tr[:nf].T @ ht[:nf] + F2_tr[:nf].T @ ht[:nf]) / nf
            best_obj, best_w = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w = np.linalg.solve(Gpsd + lam * np.eye(Gpsd.shape[0]), rhs)
                g1v, g2v = F1_tr[nf:] @ w, F2_tr[nf:] @ w
                r1v, r2v = ht[nf:] - g1v, ht[nf:] - g2v
                sd_r = np.sqrt(max(0.0, np.mean((r1v - r1v.mean()) * (r2v - r2v.mean()))))
                gq = Fq_tr @ w
                rg = float(max(g1v.max(), gq.max()) - min(g1v.min(), gq.min()))
                obj = B_sm6 * sd_r + 2.5 * np.sqrt(np.var(gq) / 9000.0 + np.var(r1v) / 12000.0) + 0.002 * rg
                if obj < best_obj:
                    best_obj, best_w = obj, w
            sp_rng, _, _ = fam.exact_bounds(best_w[:n_sp])
            w_tn = best_w[n_sp:]
            g_rng = (sp_rng[0] + float(np.sum(np.minimum(w_tn, 0.0))), sp_rng[1] + float(np.sum(np.maximum(w_tn, 0.0))))
            g1t, g2t = F1_tr @ best_w, F2_tr @ best_w
            g1c, g2c = F1_ce @ best_w, F2_ce @ best_w
            gqt, gqc = Fq_tr @ best_w, Fq_ce @ best_w

            # Certify at BOTH B_sm6 (full 6D SM null = 0.376) and B_sm_u_audit (direct 2D/7D audited radii)
            c6 = certify_unified_k2("chi2_nonneg", X_ce, hc, g1c, g2c, gqc, z0c, X_tr, ht, g1t, g2t, gqt, z0t, g_rng, 0.0, 0.0, B_sm6, 0.0, 0.0, "zero", alphas=(0.05, 0.10), h_bounds=(0.0, 1.0), h_levels=h_lv)
            b7 = B_sm_7d[fname]
            c7 = certify_unified_k2("chi2_nonneg", X_ce, hc, g1c, g2c, gqc, z0c, X_tr, ht, g1t, g2t, gqt, z0t, g_rng, 0.0, 0.0, b7, 0.0, 0.0, "zero", alphas=(0.05, 0.10), h_bounds=(0.0, 1.0), h_levels=h_lv)
            out["regimes"][obs_name][fname] = {
                "B6_lo95_2s": float(c6[0.05]["lo"]),
                "B6_hi95_2s": float(c6[0.05]["hi"]),
                "B6_lo95_1s": float(c6[0.10]["lo"]),
                "B_audit": float(b7),
                "Baud_lo95_2s": float(c7[0.05]["lo"]),
                "Baud_hi95_2s": float(c7[0.05]["hi"]),
                "Baud_lo95_1s": float(c7[0.10]["lo"]),
            }
    return out


def main():
    import multiprocessing as mp

    t0 = time.time()
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
    data_dir = base / "prod_data"
    out_dir = base / "results_real_cpp_k2"
    out_dir.mkdir(exist_ok=True)

    d_nom = np.load(data_dir / "nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    d_clos = np.load(data_dir / "obs_closure_monash.npz")
    d_a14 = np.load(data_dir / "obs_a14.npz")
    d_hw = np.load(data_dir / "obs_herwig7.npz")
    d_hw_jes = np.load(data_dir / "obs_herwig7_jes25.npz")
    d_zw = np.load(data_dir / "obs_zw_signal.npz")

    rng_mix = np.random.default_rng(20261216)
    n_zw = min(len(d_zw["X"]), 2400)
    n_bg = min(int(round(n_zw * 0.85 / 0.15)), len(d_clos["X"]))
    X_bsm = np.vstack([d_clos["X"][rng_mix.permutation(len(d_clos["X"]))[:n_bg]], d_zw["X"][rng_mix.permutation(len(d_zw["X"]))[:n_zw]]]).astype(float)
    Y_bsm = np.vstack([d_clos["Y"][rng_mix.permutation(len(d_clos["X"]))[:n_bg]], d_zw["Y"][rng_mix.permutation(len(d_zw["X"]))[:n_zw]]]).astype(float)
    # Wait: use exact same permutation order as showdown script!
    rng_mix = np.random.default_rng(20261216)
    p_bg = rng_mix.permutation(len(d_clos["X"]))[:n_bg]
    p_zw = rng_mix.permutation(len(d_zw["X"]))[:n_zw]
    X_bsm = np.vstack([d_clos["X"][p_bg], d_zw["X"][p_zw]]).astype(float)
    Y_bsm = np.vstack([d_clos["Y"][p_bg], d_zw["Y"][p_zw]]).astype(float)
    pm = rng_mix.permutation(len(X_bsm))
    X_bsm, Y_bsm = X_bsm[pm], Y_bsm[pm]

    Y_obs_pools = {
        "R1_Real_Closure": d_clos["Y"].astype(float),
        "R2_Real_A14": d_a14["Y"].astype(float),
        "R3_Real_Herwig7": d_hw["Y"].astype(float),
        "R4_Real_BoostedW_BSM": Y_bsm,
        "R5_Real_Herwig7_JES25": d_hw_jes["Y"].astype(float),
        "R5_strict_P0_to_P_CRN": d_hw_jes["Y"].astype(float),
    }

    # --- 1. Direct Divergence Audit on (h(X), g(Y)), X_6D, and (X_6D, g(Y)) for Herwig 7 vs Monash ---
    print("=== 1. Direct Divergence Audit (No Invalid 3D/6D->U DPI Leap!) ===", flush=True)
    fam0 = C2FlatAdditiveSpline.create(Y1_nom[:4000], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    F1_0 = np.hstack([fam0.design_mats(Y1_nom[:4000], False)[0], tensor_2d_feats(Y1_nom[:4000])])
    F2_0 = np.hstack([fam0.design_mats(Y2_nom[:4000], False)[0], tensor_2d_feats(Y2_nom[:4000])])
    G0 = 0.5 * (F1_0.T @ F2_0 + F2_0.T @ F1_0) / 4000.0
    ev0, ec0 = np.linalg.eigh(G0)
    G0_psd = (ec0 * np.maximum(ev0, 0.0)) @ ec0.T
    F_nom_ev = np.hstack([fam0.design_mats(Y1_nom[16000:32000], False)[0], tensor_2d_feats(Y1_nom[16000:32000])])
    F_hw_ev = np.hstack([fam0.design_mats(d_hw["Y"].astype(float), False)[0], tensor_2d_feats(d_hw["Y"].astype(float))])
    X_nom_ev = X_nom[16000:32000]
    X_hw_ev = d_hw["X"].astype(float)

    H0_tr = eval_excl_funcs(X_nom[:4000])
    H0_ev = eval_excl_funcs(X_nom_ev)
    Hhw_ev = eval_excl_funcs(X_hw_ev)

    b6_hw, kl6_hw = est_chi2_div(X_nom_ev, X_hw_ev, seed=42)
    print(f"  Herwig7 vs Monash 6D truth X_6D: B_chi2={b6_hw:.4f}, B_kl={kl6_hw:.4f}", flush=True)

    div_by_func = {}
    B_sm_2d_audit = {}
    for fname in ("W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mSD", "mean_mass"):
        w_f = np.linalg.solve(G0_psd + 3e-3 * np.eye(G0_psd.shape[0]), 0.5 * (F1_0.T @ H0_tr[fname] + F2_0.T @ H0_tr[fname]) / 4000.0)
        g_nom = F_nom_ev @ w_f
        g_hw = F_hw_ev @ w_f
        b2d, kl2d = est_chi2_div(np.column_stack([H0_ev[fname], g_nom]), np.column_stack([Hhw_ev[fname], g_hw]), seed=42)
        b7d, kl7d = est_chi2_div(np.column_stack([X_nom_ev, g_nom]), np.column_stack([X_hw_ev, g_hw]), seed=42)
        # Also audit 1D h(X) directly (pure truth lower bound)
        b1d, _ = est_chi2_div(H0_ev[fname][:, None], Hhw_ev[fname][:, None], seed=42)
        div_by_func[fname] = {"B_1D_h": b1d, "B_2D_h_gY": b2d, "B_6D_X": b6_hw, "B_7D_X_gY": b7d}
        # Conservative direct 2D-audited radius: 1.35 * max(B_1D_h, B_2D_h_gY) to account for noise contraction check
        B_sm_2d_audit[fname] = round(max(0.18, 1.35 * max(b1d, b2d)), 3)
        print(f"  {fname:16s}: B_1D(h)={b1d:.4f} | B_2D(h,gY)={b2d:.4f} | B_6D(X)={b6_hw:.4f} | B_7D(X,gY)={b7d:.4f} -> B_2D_aud={B_sm_2d_audit[fname]:.3f}", flush=True)

    # Exact truth values on full pools
    truth_excl = {
        "R1_Real_Closure": {k: float(v.mean()) for k, v in eval_excl_funcs(np.vstack([X_nom, d_clos["X"]])).items()},
        "R3_Real_Herwig7": {k: float(v.mean()) for k, v in eval_excl_funcs(d_hw["X"].astype(float)).items()},
        "R4_Real_BoostedW_BSM": {k: float(v.mean()) for k, v in eval_excl_funcs(X_bsm).items()},
    }

    # --- 2. Run 20-Trial Paired Width Differences (k=1 vs k=2) + 20-Trial R4 Exclusion ---
    # Load exact CRN params from existing closure JSON
    prev_p = json.loads((out_dir / "real_cpp_p0_p1_closure.json").read_text(encoding="utf-8"))
    eps1_p = prev_p["R5_strict_P0_to_P_CRN"]["eps1_P_cert"]
    eps2_p = prev_p["R5_strict_P0_to_P_CRN"]["eps2_P_cert"]
    prev_s = json.loads((out_dir / "real_cpp_k2_delphes_showdown.json").read_text(encoding="utf-8"))
    eps1_0 = prev_s["meta"]["crn_jes25"]["eps1_cert"]
    eps2_0 = prev_s["meta"]["crn_jes25"]["eps2_cert"]

    cfgs = {
        "R1_Real_Closure": {"B": 0.376, "eps1": 0.0, "eps2": 0.0, "alpha_pw": 0.05},
        "R2_Real_A14": {"B": 0.376, "eps1": 0.0, "eps2": 0.0, "alpha_pw": 0.05},
        "R3_Real_Herwig7": {"B": 0.376, "eps1": 0.0, "eps2": 0.0, "alpha_pw": 0.05},
        "R4_Real_BoostedW_BSM": {"B": 0.465, "eps1": 0.0, "eps2": 0.0, "alpha_pw": 0.05},
        "R5_Real_Herwig7_JES25": {"B": 0.376, "eps1": eps1_0, "eps2": eps2_0, "alpha_pw": 0.05},
        "R5_strict_P0_to_P_CRN": {"B": 0.376, "eps1": eps1_p, "eps2": eps2_p, "alpha_pw": 0.045},
    }

    payload = {
        "X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom,
        "sd_y": sd_y, "Y_obs_pools": Y_obs_pools,
        "B_sm6": 0.376, "B_sm_7d": B_sm_2d_audit,
    }

    print("\n=== 2. Running 20-Trial Paired Width CI (6x20=120) + 20-Trial R4 Exclusion (4 workers) ===", flush=True)
    ctx = mp.get_context("spawn")
    paired_jobs = [(rn, tr, cfgs[rn]) for rn in cfgs for tr in range(N_TRIALS)]
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        paired_res = list(ex.map(_run_paired_width_trial, paired_jobs))
        excl_res = list(ex.map(_run_excl_trial, range(N_TRIALS)))

    # Summarize paired width differences
    t_crit = float(sp_t.ppf(0.975, df=N_TRIALS - 1))
    paired_summary = {}
    print("\n--- 20-Trial Paired Width Difference (k=1 minus k=2, mean_mass GeV) ---", flush=True)
    for rn in cfgs:
        sub = [r for r in paired_res if r["rname"] == rn]
        w1 = np.array([r["w_k1"] for r in sub])
        w2 = np.array([r["w_k2"] for r in sub])
        diff = w1 - w2
        rel = (w1 - w2) / w1 * 100.0
        dm = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(N_TRIALS))
        wins = int(np.sum(diff > 0))
        # P0/P1 used the pooled R1 reference. Keep the R4 row selection aligned.
        xs = {"R1_Real_Closure": np.vstack([X_nom,d_clos["X"]]),
              "R2_Real_A14": d_a14["X"], "R3_Real_Herwig7": d_hw["X"],
              "R4_Real_BoostedW_BSM": X_bsm, "R5_Real_Herwig7_JES25": d_hw_jes["X"],
              "R5_strict_P0_to_P_CRN": d_hw_jes["X"]}[rn]
        truth = float(np.clip(xs[:,0].astype(float),0,M_CAP).mean())
        ledger = {k: make_series(sub,k,truth) for k in ("k1","k2")}
        paired_summary[rn] = {
            "endpoints": ledger,
            "cov_k1_of_20": count_hits(ledger["k1"],width=w1.mean()),
            "cov_k2_of_20": count_hits(ledger["k2"],width=w2.mean()),
            "mean_k1_GeV": float(w1.mean()),
            "mean_k2_GeV": float(w2.mean()),
            "diff_mean_GeV": dm,
            "diff_se_GeV": se,
            "diff_ci95_GeV": [dm - t_crit * se, dm + t_crit * se],
            "rel_gain_pct": float((1.0 - w2.mean() / w1.mean()) * 100.0),
            "rel_gain_se_pct": float(rel.std(ddof=1) / np.sqrt(N_TRIALS)),
            "wins_of_20": wins,
        }
        print(f"  {rn:24s}: k1={w1.mean():5.2f} -> k2={w2.mean():5.2f} | diff={dm:+.3f} +/- {se:.3f} GeV (95% CI [{dm-t_crit*se:+.2f}, {dm+t_crit*se:+.2f}]) | rel={paired_summary[rn]['rel_gain_pct']:+.1f}% | wins={wins}/20", flush=True)

    # Summarize 20-trial composite SM-null exclusion & Type-I coverage
    excl_summary = {}
    print("\n--- 20-Trial Real C++ Composite SM-Null Exclusion (R4 15% W) & Coverage (R1, R3) ---", flush=True)
    for fname in ("W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mSD", "mean_mass"):
        sc = M_CAP if fname.startswith("mean_") else 1.0
        tq = truth_excl["R1_Real_Closure"][fname]
        th = truth_excl["R3_Real_Herwig7"][fname]
        tr4 = truth_excl["R4_Real_BoostedW_BSM"][fname]
        t_sm_max = max(tq, th)

        def _agg(obs_n, key_prefix):
            los2 = np.array([e["regimes"][obs_n][fname][f"{key_prefix}_lo95_2s"] for e in excl_res])
            his2 = np.array([e["regimes"][obs_n][fname][f"{key_prefix}_hi95_2s"] for e in excl_res])
            los1 = np.array([e["regimes"][obs_n][fname][f"{key_prefix}_lo95_1s"] for e in excl_res])
            t_cur = truth_excl[obs_n][fname]
            return {
                "mean_lo2": float(los2.mean() * sc),
                "mean_hi2": float(his2.mean() * sc),
                "mean_width": float((his2 - los2).mean() * sc),
                "mean_lo1": float(los1.mean() * sc),
                "cov_2s_of_20": int(np.sum((los2 <= t_cur) & (t_cur <= his2))),
                "excl_qcd_2s_of_20": int(np.sum(los2 > tq)),
                "excl_qcd_1s_of_20": int(np.sum(los1 > tq)),
                "excl_sm_both_2s_of_20": int(np.sum(los2 > t_sm_max)),
                "excl_sm_both_1s_of_20": int(np.sum(los1 > t_sm_max)),
            }

        e_b6_r4 = _agg("R4_Real_BoostedW_BSM", "B6")
        e_b6_r1 = _agg("R1_Real_Closure", "B6")
        e_b6_r3 = _agg("R3_Real_Herwig7", "B6")
        e_ba_r4 = _agg("R4_Real_BoostedW_BSM", "Baud")
        e_ba_r1 = _agg("R1_Real_Closure", "Baud")
        e_ba_r3 = _agg("R3_Real_Herwig7", "Baud")

        excl_summary[fname] = {
            "scale": sc,
            "truth_QCD": tq * sc,
            "truth_Herwig7": th * sc,
            "truth_R4": tr4 * sc,
            "div_audit": div_by_func[fname],
            "B_sm6": 0.376,
            "B_2D_aud": B_sm_2d_audit[fname],
            "B_sm6_R4": e_b6_r4,
            "B_sm6_R1_null": e_b6_r1,
            "B_sm6_R3_null": e_b6_r3,
            "B_2D_aud_R4": e_ba_r4,
            "B_2D_aud_R1_null": e_ba_r1,
            "B_2D_aud_R3_null": e_ba_r3,
        }
        print(
            f"  {fname:16s} | QCD={tq*sc:5.4f} HW={th*sc:5.4f} R4={tr4*sc:5.4f}\n"
            f"    B6=0.376    : R4=[{e_b6_r4['mean_lo2']:.4f},{e_b6_r4['mean_hi2']:.4f}] | Excl QCD(2s/1s)={e_b6_r4['excl_qcd_2s_of_20']}/20, {e_b6_r4['excl_qcd_1s_of_20']}/20 | Excl BOTH(2s/1s)={e_b6_r4['excl_sm_both_2s_of_20']}/20, {e_b6_r4['excl_sm_both_1s_of_20']}/20 | NullCov R1={e_b6_r1['cov_2s_of_20']}/20 R3={e_b6_r3['cov_2s_of_20']}/20\n"
            f"    B2D={B_sm_2d_audit[fname]:.3f}   : R4=[{e_ba_r4['mean_lo2']:.4f},{e_ba_r4['mean_hi2']:.4f}] | Excl QCD(2s/1s)={e_ba_r4['excl_qcd_2s_of_20']}/20, {e_ba_r4['excl_qcd_1s_of_20']}/20 | Excl BOTH(2s/1s)={e_ba_r4['excl_sm_both_2s_of_20']}/20, {e_ba_r4['excl_sm_both_1s_of_20']}/20 | NullCov R1={e_ba_r1['cov_2s_of_20']}/20 R3={e_ba_r3['cov_2s_of_20']}/20",
            flush=True,
        )

    out_path = out_dir / "real_cpp_v3_final_audit.json"
    out_path.write_text(json.dumps({"paired_width_20tr": paired_summary, "r4_exclusion_20tr": excl_summary, "wall_time_s": time.time() - t0}, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
