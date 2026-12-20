
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    _build_obs_score,
    _tune_coupled_bet_general,
    certify_archival_s1_coupled,
    certify_unified_k2,
    fit_truth_proposal_mhat_6d,
    kl_dpsi,
    kl_exact_local_curvature,
    kl_exact_score_upper_bound,
    kl_psi,
)

BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)
M_CAP = 160.0
N_CALLS, M_PAIR, N_OBS = 32000, 16000, 12000


def certify_kl_continuous_h_cond(
    X_cert, h_cert, gY1_cert, gY2_cert, gY_obs_cert, gsq_obs_cert,
    X_tr, h_tr, gY1_tr, gY2_tr, gY_obs_tr, gsq_obs_tr,
    g_range, L_g, beta_g, eps1, eps2, transport_mode, B_kl, alpha=0.05, n_q=8,
):
    """Exact conditional-h LQM-KL for continuous h in [0, 1] using Q deterministic h-intervals."""
    m, nQ = len(h_cert), len(gY_obs_cert)
    g_lo, g_hi = g_range
    rms_g_tr = float(np.sqrt(max(float(np.mean(gsq_obs_tr)), 1e-10)))
    alpha_Q = eps2 / max(rms_g_tr, 1e-4) if (transport_mode == "w2" and eps2 > 1e-12) else 0.0

    n_p = int(0.6 * len(h_tr))
    mhat_fn = fit_truth_proposal_mhat_6d(X_tr[:n_p], 0.5 * (gY1_tr[:n_p] + gY2_tr[:n_p]), g_lo, g_hi)
    mh_tv_raw = mhat_fn(X_tr[n_p:])
    mh_ce_raw = mhat_fn(X_cert)
    h_tv, g1_tv, g2_tv = h_tr[n_p:], gY1_tr[n_p:], gY2_tr[n_p:]

    edges = np.linspace(0.0, 1.0, n_q + 1)
    boxes = []
    mh_tv = np.empty_like(mh_tv_raw)
    mh_ce = np.empty_like(mh_ce_raw)
    for q in range(n_q):
        aq, bq = float(edges[q]), float(edges[q + 1])
        mt = (h_tv >= aq) & (h_tv <= bq if q == n_q - 1 else h_tv < bq)
        mc = (h_cert >= aq) & (h_cert <= bq if q == n_q - 1 else h_cert < bq)
        ma = max(g_lo, float(np.min(mh_tv_raw[mt])) - 0.015) if np.any(mt) else g_lo
        mb = min(g_hi, float(np.max(mh_tv_raw[mt])) + 0.015) if np.any(mt) else g_hi
        ma, mb = min(ma, mb), max(ma, mb)
        boxes.append((aq, bq, ma, mb))
        mh_tv[mt] = np.clip(mh_tv_raw[mt], ma, mb)
        mh_ce[mc] = np.clip(mh_ce_raw[mc], ma, mb)

    prop_mse_tv = max(0.0, float(np.mean((g1_tv - mh_tv) * (g2_tv - mh_tv))))
    delta = alpha / 2.0
    endpoints = {}

    def eval_s(h, mh, g1, g2, s, t, eta):
        zh = s * (h - mh) - t
        Z1 = s * (h - g1) - t
        Z2 = s * (h - g2) - t
        # Per-event exact conditional z_max(h)!
        z_max_x = (h - g_lo - t) if s > 0 else (-h + g_hi - t)
        L = kl_exact_local_curvature(zh, z_max_x, eta)
        M_S = -np.inf
        for aq, bq, ma, mb in boxes:
            zm = (aq - g_hi - t) if s > 0 else (-bq + g_lo - t)
            zx = (bq - g_lo - t) if s > 0 else (-aq + g_hi - t)
            ap = (aq - mb - t) if s > 0 else (-bq + ma - t)
            bp = (bq - ma - t) if s > 0 else (-aq + mb - t)
            M_S = max(M_S, kl_exact_score_upper_bound(zm, zx, ap, bp, eta))
        psi_v = kl_psi(zh, eta)
        S = psi_v + kl_dpsi(zh, eta) * (0.5 * (Z1 + Z2) - zh) + 0.5 * L * (Z1 - zh) * (Z2 - zh)
        return S, psi_v, L, M_S

    for sname, s in (("upper", 1.0), ("lower", -1.0)):
        G_obs_tr, M_Gs, det_c = _build_obs_score(gY_obs_tr, gsq_obs_tr, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q)
        G_obs_ce, _, _ = _build_obs_score(gY_obs_cert, gsq_obs_cert, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q)
        rh_tv = s * (h_tv - mh_tv)
        rm = float(np.max(rh_tv))
        best_pred, best_cfg = np.inf, None
        for eta in np.geomspace(0.05, 8.0, 24):
            eta = float(eta)
            t = rm + eta * float(np.log(np.mean(np.exp((rh_tv - rm) / eta))))
            zx_max = max((bq - g_lo - t) if s > 0 else (-aq + g_hi - t) for aq, bq, _, _ in boxes)
            if zx_max / eta > 10.0 and best_cfg is not None:
                continue
            if zx_max / eta > 14.0:
                continue
            S_tv, psi_tv, L_tv, M_S = eval_s(h_tv, mh_tv, g1_tv, g2_tv, s, t, eta)
            mu_psi = float(np.mean(psi_tv))
            lqm_bias = 0.5 * float(np.mean(L_tv)) * prop_mse_tv
            obs_diff = float(np.mean(S_tv)) - mu_psi
            se_diff = float(np.std(S_tv - psi_tv, ddof=1)) / np.sqrt(max(len(S_tv), 1))
            c_S_raw = mu_psi + (max(lqm_bias, obs_diff - 0.5 * se_diff) if obs_diff > 0.0 else lqm_bias)
            b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tv, c_S_raw, M_S, G_obs_tr, M_Gs, m, nQ, delta)
            pred = det_c + t + eta * (B_kl - 1.0) + pe
            if pred < best_pred:
                best_pred, best_cfg = pred, (t, eta, b, c_S_s, c_Q, M_S)
        t, eta, b, c_S, c_Q, M_S = best_cfg
        D = m * b
        S_ce, _, _, _ = eval_s(h_cert, mh_ce, gY1_cert, gY2_cert, s, t, eta)
        if not (np.all(S_ce <= M_S + 1e-09 * max(1.0, M_S))):
            raise ValueError(f'Cap exceeded: {S_ce.max()} > {M_S}')
        fac_S = 1.0 + b * (c_S - S_ce)
        fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
        if not (np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
            raise ValueError('invariant violated: np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)')
        U_raw = det_c + t + eta * (B_kl - 1.0) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
        endpoints[sname] = float(U_raw)
    return max(0.0, -endpoints["lower"]), min(1.0, endpoints["upper"])


def main():
    t0 = time.time()
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
    p_json = base / "results_real_cpp_k2/real_cpp_k2_delphes_showdown.json"
    data = json.loads(p_json.read_text())
    d_nom = np.load(base / "prod_data/nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(np.float64), d_nom["Y1"].astype(np.float64), d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)

    d_clos = np.load(base / "prod_data/obs_closure_monash.npz")
    d_zw = np.load(base / "prod_data/obs_zw_signal.npz")
    rng_mix = np.random.default_rng(20261216)
    n_zw = min(len(d_zw["X"]), 2400)
    n_bg = min(int(round(n_zw * 0.85 / 0.15)), len(d_clos["X"]))
    Y_bsm = np.vstack([d_clos["Y"][rng_mix.permutation(len(d_clos["X"]))[:n_bg]], d_zw["Y"][rng_mix.permutation(len(d_zw["X"]))[:n_zw]]]).astype(np.float64)
    Y_bsm = Y_bsm[rng_mix.permutation(len(Y_bsm))]

    rname = "R4_Real_BoostedW_BSM"
    cfg = data["meta"]["budgets"][rname]
    B, B_kl = cfg["B"], cfg["B_kl"]

    w_new_list = []
    w_k1_l2_list = []
    w_k2_l2_list = []
    for tr in range(5):
        rng = np.random.default_rng(10000 + 137 * tr + (sum(ord(c) for c in rname) % 997))
        p_nom = rng.permutation(len(X_nom))
        p_obs = rng.permutation(len(Y_bsm))
        idx32, idx16, idxQ = p_nom[:N_CALLS], p_nom[:M_PAIR], p_obs[:N_OBS]
        X16, Y1_16, Y2_16 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
        h16 = np.clip(X16[:, 0], 0.0, M_CAP) / M_CAP
        X32, Y32 = X_nom[idx32], Y1_nom[idx32]
        h32 = np.clip(X32[:, 0], 0.0, M_CAP) / M_CAP
        Yq = Y_bsm[idxQ]

        n_tr_p, n_tr_q, n_tr_s1 = int(0.25 * M_PAIR), int(0.25 * N_OBS), int(0.25 * N_CALLS)
        fam = C2FlatAdditiveSpline.create(Y1_16[:n_tr_p], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
        A0_1_tr, A1_1_tr, A2_1_tr = fam.design_mats(Y1_16[:n_tr_p], need_derivs=True)
        A0_2_tr, _, _ = fam.design_mats(Y2_16[:n_tr_p], need_derivs=False)
        A0_1_ce, _, _ = fam.design_mats(Y1_16[n_tr_p:], need_derivs=False)
        A0_2_ce, _, _ = fam.design_mats(Y2_16[n_tr_p:], need_derivs=False)
        A0_q_tr, A1_q_tr, _ = fam.design_mats(Yq[:n_tr_q], need_derivs=True)
        A0_q_ce, A1_q_ce, _ = fam.design_mats(Yq[n_tr_q:], need_derivs=True)
        gram_k2 = fam.precompute_training_gram_k2(A0_1_tr, A0_2_tr, A1_1_tr, A2_1_tr)

        br = fam.fit_paired_bridge(h16[:n_tr_p], A0_1_tr, A0_2_tr, A0_q_tr, A1_q_tr, gram_k2, B=B, eps1=0.0, eps2=0.0, transport_mode="zero", m_cert=len(h16)-n_tr_p, nQ_cert=len(Yq)-n_tr_q)
        g1_tr, g2_tr = A0_1_tr @ br["w"], A0_2_tr @ br["w"]
        g1_ce, g2_ce = A0_1_ce @ br["w"], A0_2_ce @ br["w"]
        gq_tr, gsq_q_tr = fam.eval_val_and_grad_sq(A0_q_tr, A1_q_tr, br["w"])
        gq_ce, gsq_q_ce = fam.eval_val_and_grad_sq(A0_q_ce, A1_q_ce, br["w"])

        lo_kl, hi_kl = certify_kl_continuous_h_cond(
            X16[n_tr_p:], h16[n_tr_p:], g1_ce, g2_ce, gq_ce, gsq_q_ce,
            X16[:n_tr_p], h16[:n_tr_p], g1_tr, g2_tr, gq_tr, gsq_q_tr,
            br["g_range"], br["L_g"], br["beta_g"], 0.0, 0.0, "zero", B_kl=B_kl, alpha=0.05, n_q=8,
        )
        t_rec = data["regimes"][rname]["trials"][tr]
        old_w = (t_rec["LQM_W2_k2"]["hi_pw"][12] - t_rec["LQM_W2_k2"]["lo_pw"][12]) * M_CAP
        t_rec["LQM_W2_k2"]["lo_pw"][12] = lo_kl
        t_rec["LQM_W2_k2"]["hi_pw"][12] = hi_kl
        new_w = (hi_kl - lo_kl) * M_CAP
        w_new_list.append(new_w)
        w_k2_l2_list.append((t_rec["L2_W1_k2"]["hi_pw"][12] - t_rec["L2_W1_k2"]["lo_pw"][12]) * M_CAP)
        w_k1_l2_list.append((t_rec["Archival_k1"]["hi_pw"][12] - t_rec["Archival_k1"]["lo_pw"][12]) * M_CAP)
        tr_m = t_rec["theta_true"][12] * M_CAP
        cov = (lo_kl * M_CAP <= tr_m <= hi_kl * M_CAP)
        print(f"  [tr {tr}] R4 mean_mass cond-h LQM-KL: {old_w:.2f} -> {new_w:.2f} GeV [{lo_kl*M_CAP:.2f}, {hi_kl*M_CAP:.2f}] (truth={tr_m:.2f}, cov={cov})")

    s = data["regimes"][rname]["summary"]
    s["width_meanM_GeV_LQM_W2_k2"] = float(np.mean(w_new_list))
    s["gain_k2_vs_k1_meanM_pct"] = float((1.0 - s["width_meanM_GeV_LQM_W2_k2"] / s["width_meanM_GeV_Archival_k1"]) * 100.0)
    s["gain_LQM_W2_vs_L2W1_meanM_pct"] = float((1.0 - s["width_meanM_GeV_LQM_W2_k2"] / s["width_meanM_GeV_L2W1_k2"]) * 100.0)
    target = p_json.with_name(p_json.stem+"_continuous_h_rerun.json")
    target.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    print(f"PATCHED R4 mean_mass in {time.time()-t0:.1f}s! k=1 {s['width_meanM_GeV_Archival_k1']:.2f} -> k=2 LQM-KL {s['width_meanM_GeV_LQM_W2_k2']:.2f} GeV ({s['gain_k2_vs_k1_meanM_pct']:+.1f}% vs k=1, {s['gain_LQM_W2_vs_L2W1_meanM_pct']:+.1f}% vs L2)")

if __name__ == "__main__":
    main()
