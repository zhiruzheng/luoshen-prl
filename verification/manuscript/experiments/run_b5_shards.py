import json, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import t as sp_t
import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import run_omnifold_6d_mlp_bootstrap
from run_inpac_q4_info_limit_audit import UniversalKernel6D, fit_psd_paired_ridge

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
OUT_JSON = BASE / "results_real_cpp_k2/real_cpp_p0_p1_p2_ult_audit.json"
BIN_EDGES = np.array([0.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0, 72.0, 84.0, 98.0, 180.0], dtype=float)

_DAT = {}

def _run_10boot_shard(job):
    import os, torch
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    key, sh_id, nb_sub, ep, seed = job
    d = json.loads((BASE / f"results_real_cpp_k2/_tmp_of_{key}.json").read_text()) if False else np.load(BASE / f"results_real_cpp_k2/_tmp_of_{key}.npz")
    r = run_omnifold_6d_mlp_bootstrap(d["Yd"], d["Xs"], d["Ys"], d["Hs"], n_iter=6, n_boot=nb_sub, epochs=ep, chunk=11, seed=seed, n_bins=int(d["nbins"]))
    # Extract raw bootstrap replicates by running 10 independent 1-boot or modify? Wait: run_omnifold_6d_mlp_bootstrap returns pt and se!
    # Even better: inside worker, run mini loop returning raw boots = W_fin @ H_sim directly!
    return key, sh_id, r["pt"].tolist(), r["se"].tolist()

def _run_raw_shard(job):
    import os, gc, torch
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from inpac_certifier_core import _fit_batched_mlp_clf
    key, sh_id, n_rep, include_pt, ep, seed = job
    d = np.load(BASE / f"results_real_cpp_k2/_tmp_of_{key}.npz")
    Y_data, X_sim, Y_sim, H_sim = d["Yd"], d["Xs"], d["Ys"], d["Hs"]
    rng = np.random.default_rng(seed)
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

    K = (1 if include_pt else 0) + n_rep
    W_d = np.ones((K, n_d), dtype=np.float64)
    W_s = np.ones((K, m_s), dtype=np.float64)
    st_b = 1 if include_pt else 0
    W_d[st_b:] = rng.poisson(1.0, size=(n_rep, n_d)).astype(np.float64)
    W_s[st_b:] = rng.poisson(1.0, size=(n_rep, m_s)).astype(np.float64)
    W_d *= m_s / np.maximum(W_d.sum(axis=1, keepdims=True), 1e-8)
    W_s *= m_s / np.maximum(W_s.sum(axis=1, keepdims=True), 1e-8)

    nu = np.ones((K, m_s), dtype=np.float64)
    for it in range(6):
        mc_w = W_s * nu
        mc_w *= m_s / np.maximum(mc_w.sum(axis=1, keepdims=True), 1e-8)
        sw_y = torch.from_numpy(np.hstack([W_d, mc_w]).astype(np.float32))
        pred1 = _fit_batched_mlp_clf(Zy_t, yy_t, sw_y, epochs=ep, seed=seed + 17 * it)
        p1 = np.clip(pred1(Ys_t), 0.005, 0.995)
        omega = nu * (p1 / (1.0 - p1))
        om_w = W_s * omega
        om_w *= m_s / np.maximum(om_w.sum(axis=1, keepdims=True), 1e-8)
        sw_x = torch.from_numpy(np.hstack([om_w, W_s]).astype(np.float32))
        pred2 = _fit_batched_mlp_clf(Zx_t, yx_t, sw_x, epochs=ep, seed=seed + 17 * it + 5)
        p2 = np.clip(pred2(Xs_t), 0.005, 0.995)
        nu = p2 / (1.0 - p2)
        nu *= m_s / np.maximum((W_s * nu).sum(axis=1, keepdims=True), 1e-8)
        del pred1, pred2, sw_y, sw_x
    wf = W_s * nu
    wf /= np.maximum(wf.sum(axis=1, keepdims=True), 1e-12)
    est = (wf @ H_sim).tolist()
    return key, include_pt, est

if __name__ == "__main__":
    t0 = time.time()
    rep = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    d = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_all, Y1_all, Y2_all = d["X"].astype(float), d["Y1"].astype(float), d["Y2"].astype(float)
    rng = np.random.default_rng(20261217)
    perm = rng.permutation(len(X_all))
    X_f, Y1_f, Y2_f = X_all[perm[:16000]], Y1_all[perm[:16000]], Y2_all[perm[:16000]]
    X_v, Y1_v, Y2_v = X_all[perm[16000:24000]], Y1_all[perm[16000:24000]], Y2_all[perm[16000:24000]]
    X_tr, Y1_tr, Y2_tr = X_all[perm[:24000]], Y1_all[perm[:24000]], Y2_all[perm[:24000]]
    X_te, Y1_te, Y2_te = X_all[perm[24000:]], Y1_all[perm[24000:]], Y2_all[perm[24000:]]

    h_f, h_v = np.clip(X_f[:,0],0,160)/160.0, np.clip(X_v[:,0],0,160)/160.0
    h_tr, h_te = np.clip(X_tr[:,0],0,160)/160.0, np.clip(X_te[:,0],0,160)/160.0
    uk6 = UniversalKernel6D.fit(Y1_f, n_centers=220, seed=2026)
    lams = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    w6k, _, _ = fit_psd_paired_ridge(uk6.design(Y1_f), uk6.design(Y2_f), h_f, uk6.design(Y1_v), uk6.design(Y2_v), h_v, lams)
    g1_tr, g2_tr, g1_te = uk6.design(Y1_tr)@w6k, uk6.design(Y2_tr)@w6k, uk6.design(Y1_te)@w6k
    Y1l_tr, Y2l_tr = np.hstack([np.ones((24000,1)), Y1_tr]), np.hstack([np.ones((24000,1)), Y2_tr])
    H_lin = 0.5*(Y1l_tr.T@Y2l_tr + Y2l_tr.T@Y1l_tr)/24000 + 1e-6*np.eye(7)
    beta_lin = np.linalg.solve(H_lin, 0.5*(Y2l_tr.T@(h_tr-g1_tr) + Y1l_tr.T@(h_tr-g2_tr))/24000)
    r1_tr = (h_tr - g1_tr) - Y1l_tr@beta_lin
    mu_r, sd_r = float(np.mean(r1_tr)), float(np.std(r1_tr, ddof=1))
    z1_te = np.clip((h_te - g1_te - np.hstack([np.ones((len(h_te),1)), Y1_te])@beta_lin - mu_r)/sd_r, -3.5, 3.5)

    c_pt = rep["block1_witness_audit"]["by_radius"]["B_0.465"]["point_calibrated_SplitB"]["c"]
    c_ucb = rep["block1_witness_audit"]["by_radius"]["B_0.465"]["SplitA_frozen_UCB99_boot"]["c"]
    rng_s = np.random.default_rng(42 + 999)
    p_te = rng_s.permutation(len(Y2_te))
    ha = len(Y2_te)//2
    def mk_q(cv):
        wp = np.exp(cv * z1_te); wp /= np.sum(wp)
        wm = np.exp(-cv * z1_te); wm /= np.sum(wm)
        ia, ib = p_te[:ha], p_te[ha:]
        Qp = np.vstack([Y2_te[rng_s.choice(ia, 6000, True, wp[ia]/wp[ia].sum())], Y2_te[rng_s.choice(ib, 6000, True, wp[ib]/wp[ib].sum())]])
        Qm = np.vstack([Y2_te[rng_s.choice(ia, 6000, True, wm[ia]/wm[ia].sum())], Y2_te[rng_s.choice(ib, 6000, True, wm[ib]/wm[ib].sum())]])
        return Qp, Qm
    Qp_pt, Qm_pt = mk_q(c_pt)
    Qp_ucb, Qm_ucb = mk_q(c_ucb)

    d_r1 = np.load(BASE / "prod_data/obs_closure_monash.npz")
    d_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")
    rng_r4 = np.random.default_rng(9100)
    idx32 = rng_r4.permutation(len(X_all))[:32000]
    iq = rng_r4.choice(len(d_r1["Y"]), 10200, False)
    iw = rng_r4.choice(len(d_zw["Y"]), 1800, False)
    pm = rng_r4.permutation(12000)
    X_mix = np.vstack([d_r1["X"][iq], d_zw["X"][iw]]).astype(float)[pm]
    Y_mix = np.vstack([d_r1["Y"][iq], d_zw["Y"][iw]]).astype(float)[pm]

    def build_H(X):
        m = X[:,0]
        H = np.zeros((len(m), 12), float)
        for b in range(9): H[:,b] = ((m >= BIN_EDGES[b]) & (m < BIN_EDGES[b+1])).astype(float)
        H[:,9] = (m >= BIN_EDGES[9]).astype(float)
        H[:,10] = m
        H[:,11] = ((m >= 68.0) & (m <= 92.0)).astype(float)
        return H
    th_r4 = build_H(X_mix).mean(0)

    datasets = {
        "wb_pt_p": (Qp_pt, X_tr, Y1_tr, X_tr[:,0:1], 12),
        "wb_pt_m": (Qm_pt, X_tr, Y1_tr, X_tr[:,0:1], 12),
        "wb_ucb_p": (Qp_ucb, X_tr, Y1_tr, X_tr[:,0:1], 12),
        "wb_ucb_m": (Qm_ucb, X_tr, Y1_tr, X_tr[:,0:1], 12),
        "r4": (Y_mix, X_all[idx32], Y1_all[idx32], build_H(X_all[idx32]), 14),
    }
    jobs = []
    for k, (Yd, Xs, Ys, Hs, ep) in datasets.items():
        np.savez(BASE / f"results_real_cpp_k2/_tmp_of_{k}.npz", Yd=Yd, Xs=Xs, Ys=Ys, Hs=Hs)
        # 10 shards of 10 bootstrap replicates each = 100 cold-start bootstrap replicates!
        for sh in range(10):
            jobs.append((k, sh, 10, (sh == 0), ep, 10000 + 97 * sh + (sum(ord(c) for c in k) % 500)))

    pts = {}
    boots = {k: [] for k in datasets}
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_run_raw_shard, j) for j in jobs]
        done_c = 0
        for f in as_completed(futs):
            k, inc, est = f.result()
            done_c += 1
            if inc:
                pts[k] = np.array(est[0], dtype=float)
                boots[k].extend(est[1:])
            else:
                boots[k].extend(est)
            if done_c % 10 == 0 or done_c == len(jobs):
                print(f"  completed {done_c}/{len(jobs)} shards ({time.time()-t0:.1f}s)", flush=True)

    for k in datasets:
        (BASE / f"results_real_cpp_k2/_tmp_of_{k}.npz").unlink(missing_ok=True)

    def summ_1d(k):
        pt = float(pts[k][0])
        b = np.array(boots[k], dtype=float)[:, 0]
        se = float(np.std(b, ddof=1))
        tcrit = float(sp_t.ppf(0.975, df=len(b)-1))
        return {"n_boot": len(b), "pt": pt, "se": se, "ci95_t": [pt - tcrit*se, pt + tcrit*se],
                "ci95_pct": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}

    r4_pt = pts["r4"]
    r4_b = np.array(boots["r4"], dtype=float)
    r4_se = np.std(r4_b, axis=0, ddof=1)
    z_all = np.abs(r4_b[:, :10] - r4_b[:, :10].mean(0)) / np.maximum(r4_se[:10], 1e-8)
    q_maxt = float(np.quantile(np.max(z_all, axis=1), 0.95))
    t_sim = max(q_maxt, float(sp_t.ppf(1.0 - 0.05 / 20.0, df=len(r4_b)-1)))
    lo_sim, hi_sim = r4_pt[:10] - t_sim * r4_se[:10], r4_pt[:10] + t_sim * r4_se[:10]
    cov_sim10 = bool(np.all((th_r4[:10] >= lo_sim) & (th_r4[:10] <= hi_sim)))
    # Also full 9-dof covariance chi2 band on first 9 independent bins!
    diff9 = r4_pt[:9] - th_r4[:9]
    cov9 = np.cov(r4_b[:, :9], rowvar=False) + 1e-10 * np.eye(9)
    chi2_stat = float(diff9 @ np.linalg.solve(cov9, diff9))
    from scipy.stats import chi2 as sp_chi2
    cov_chi2_10bin = bool(chi2_stat <= float(sp_chi2.ppf(0.95, df=9)))

    t_pw = float(sp_t.ppf(0.975, df=len(r4_b)-1))
    ww_ci_t = [float(r4_pt[11] - t_pw * r4_se[11]), float(r4_pt[11] + t_pw * r4_se[11])]
    ww_ci_pct = [float(np.quantile(r4_b[:, 11], 0.025)), float(np.quantile(r4_b[:, 11], 0.975))]
    wb_widths = BIN_EDGES[1:] - BIN_EDGES[:-1]
    w1_r4 = float(np.sum(np.abs(np.cumsum(r4_pt[:10] - th_r4[:10])[:-1]) * wb_widths[:-1]))

    b5 = {
        "wb_100boot_pt_cal": {"Qplus": summ_1d("wb_pt_p"), "Qminus": summ_1d("wb_pt_m"),
                              "recovered_gap_GeV": float(pts["wb_pt_p"][0] - pts["wb_pt_m"][0])},
        "wb_100boot_SplitA_UCB99": {"Qplus": summ_1d("wb_ucb_p"), "Qminus": summ_1d("wb_ucb_m"),
                                    "recovered_gap_GeV": float(pts["wb_ucb_p"][0] - pts["wb_ucb_m"][0])},
        "r4_100boot": {
            "n_boot": int(len(r4_b)),
            "W1_GeV": w1_r4,
            "sim10_maxt_cov": cov_sim10,
            "sim10_chi2_cov": cov_chi2_10bin,
            "chi2_stat_df9": chi2_stat,
            "chi2_crit95_df9": float(sp_chi2.ppf(0.95, df=9)),
            "W_win_true": float(th_r4[11]),
            "W_win_pt": float(r4_pt[11]),
            "W_win_ci95_t": ww_ci_t,
            "W_win_ci95_pct": ww_ci_pct,
            "W_win_cov_t": bool(ww_ci_t[0] <= th_r4[11] <= ww_ci_t[1]),
            "W_win_cov_pct": bool(ww_ci_pct[0] <= th_r4[11] <= ww_ci_pct[1]),
        },
    }
    rep["block5_omnifold_100boot"] = b5
    OUT_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("BLOCK 5 RESULT:", json.dumps(b5, indent=2), flush=True)
