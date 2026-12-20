# -*- coding: utf-8 -*-
"""Fast checkpointed completion of Prof. Liang Li's remaining experiments (~5 min total on 12 cores):
  - Stage A (~2.5 min): Part 3 Bias-Variance Pareto Sweeps on R3 & R4 (6 trials, iter=1,2,4,6,10,15 + MM-KL ls sweep + R4 ablation)
  - Stage B (~3.0 min): Part 2 R4 Signal-Fraction Scan f_W in {0%, 1%, 2%, 5%, 10%, 15%} (20 trials cert/excl + 6 trials point estimators)
  Saves separate JSON checkpoints immediately after each stage!
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

import sys as _sys
from pathlib import Path as _Path
for _p in (_Path(__file__).resolve().parent.parent / "src", _Path(__file__).resolve().parent):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
    paired_mm_kl_weights_6d,
    w1_binned,
)
from run_inpac_p0_p1_closure import single_mm_kl_weights_6d
from run_inpac_profli_closure import (
    BIN_EDGES,
    M_CAP,
    N_CALLS,
    N_OBS,
    agg_bias_var,
    eval_H,
    fixed_hp_mm_kl,
    run_omnifold_point_6d,
)

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
_G = {}


def _init_w(payload):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    _G.update(payload)


def _sample_obs_shuffled(rname: str, rng: np.random.Generator, f_w: float | None = None) -> np.ndarray:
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
        return _sample_obs_shuffled(rname, rng, f_w=0.15)
    Ypool = _G["obs"][rname]["Y"]
    return Ypool[rng.choice(len(Ypool), size=N_OBS, replace=(N_OBS > len(Ypool)))]


def _job_part3(job):
    rname, tr = job
    rng = np.random.default_rng(82000 + 277 * tr + (sum(ord(c) for c in rname) % 991))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs_shuffled(rname, rng)
    H32, H16 = eval_H(X32), eval_H(X16)
    truth = _G["truths"][rname]

    snaps = (1, 2, 4, 6, 10, 15)
    s1, _ = run_omnifold_point_6d(Y_obs, X32, Y32, None, mode="k1", n_iter=15, epochs=12, seed=4100 + 31 * tr, snap_iters=snaps)
    s2, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_paired", n_iter=15, epochs=12, seed=5100 + 31 * tr, snap_iters=snaps)

    out = {"of_iter_k1": {}, "of_iter_k2p": {}, "mm_ls_k1": {}, "mm_ls_k2": {}}
    for nit in snaps:
        e1 = s1[nit] @ H32
        out["of_iter_k1"][str(nit)] = {"W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)), "W_win": float(e1[10]), "mean_mass": float(e1[11])}
        e2 = s2[nit] @ H16
        out["of_iter_k2p"][str(nit)] = {"W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)), "W_win": float(e2[10]), "mean_mass": float(e2[11])}

    for ls in (1e-4, 8e-4, 5e-3, 4e-2, 2e-1):
        w1 = fixed_hp_mm_kl(X32, Y32, None, Y_obs, ls=ls, vw=0.0, paired=False)
        e1 = w1 @ H32
        out["mm_ls_k1"][f"{ls:g}"] = {"W1": float(w1_binned(e1[:10], truth[:10], BIN_EDGES)), "W_win": float(e1[10]), "mean_mass": float(e1[11])}
        w2 = fixed_hp_mm_kl(X16, Y16_1, Y16_2, Y_obs, ls=ls, vw=0.06, paired=True)
        e2 = w2 @ H16
        out["mm_ls_k2"][f"{ls:g}"] = {"W1": float(w1_binned(e2[:10], truth[:10], BIN_EDGES)), "W_win": float(e2[10]), "mean_mass": float(e2[11])}

    if rname == "R4_BoostedW_15pct":
        w_pm_vw0 = fixed_hp_mm_kl(X16, Y16_1, Y16_2, Y_obs, ls=8e-4, vw=0.0, paired=True)
        ep0 = w_pm_vw0 @ H16
        out["r4_extra"] = {"PairedMM_vw0_k2": {"W1": float(w1_binned(ep0[:10], truth[:10], BIN_EDGES)), "W_win": float(ep0[10]), "mean_mass": float(ep0[11])}}
    gc.collect()
    return rname, tr, out


def _job_part2_cert(job):
    """Fast pure-NumPy certification + exclusion (20 trials x 6 f_W)."""
    fw, tr = job
    rng = np.random.default_rng(93000 + 199 * tr + int(round(fw * 1000)))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    sd_y = _G["sd_y"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs_shuffled("FW_SCAN", rng, f_w=fw)

    H_qcd, H_hw7, H_w = _G["truths"]["R1_Closure"], _G["truths"]["R3_Herwig7"], _G["truths"]["ZW_sig"]
    truth = (1.0 - fw) * H_qcd + fw * H_w

    n_tr2, n_tr1, nQ_tr = 4000, 8000, 3000
    fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr2], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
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

    fam1 = C2FlatAdditiveSpline.create(Y32[:n_tr1], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    K1_tr, _, _ = fam1.design_mats(Y32[:n_tr1], False)
    K1_ce, _, _ = fam1.design_mats(Y32[n_tr1:], False)
    K1q_tr, K1qd1_tr, _ = fam1.design_mats(Y_obs[:nQ_tr], True)
    K1q_ce, K1qd1_ce, _ = fam1.design_mats(Y_obs[nQ_tr:], True)
    nf1 = int(0.6 * n_tr1)
    G1_m = (K1_tr[:nf1].T @ K1_tr[:nf1]) / nf1

    H16_all, H32_all = eval_H(X16), eval_H(X32)
    cert_res = {}
    for oname, col, sc, B_main, B_2d in [
        ("mean_mass", 11, M_CAP, 0.465, None),
        ("W_1D_step", 10, 1.0, 0.376, 0.180),
        ("W_2D_mSD_smooth", 12, 1.0, 0.376, 0.185),
        ("W_2D_smooth", 13, 1.0, 0.376, 0.180),
    ]:
        ht, hc = H16_all[:n_tr2, col] / sc, H16_all[n_tr2:, col] / sc
        rhs = 0.5 * (F1_tr[:nf].T @ ht[:nf] + F2_tr[:nf].T @ ht[:nf]) / nf
        best_o, best_w = 1e18, None
        for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
            w = np.linalg.solve(G2_psd + lam * P_id, rhs)
            obj = max(0.0, float(np.mean((ht[nf:] - F1_tr[nf:] @ w) * (ht[nf:] - F2_tr[nf:] @ w)))) + float(np.var(Fq_tr @ w, ddof=1)) / len(Fq_ce)
            if obj < best_o:
                best_o, best_w = obj, w
        g1_tr, g2_tr, g1_ce, g2_ce = F1_tr @ best_w, F2_tr @ best_w, F1_ce @ best_w, F2_ce @ best_w
        gq_tr, gsq_tr = fam.eval_val_and_grad_sq(Fq_tr, Fqd1_tr, best_w)
        gq_ce, gsq_ce = fam.eval_val_and_grad_sq(Fq_ce, Fqd1_ce, best_w)
        g_rng, L_g, beta_g = fam.exact_bounds(best_w)
        prior_m = "chi2_zeroslack" if oname == "mean_mass" else "chi2_nonneg"
        t_mode = "w2" if oname == "mean_mass" else "zero"
        h_lv = (0.0, 1.0) if oname == "W_1D_step" else None

        c_main = certify_unified_k2(
            prior_m, X16[n_tr2:], hc, g1_ce, g2_ce, gq_ce, gsq_ce,
            X16[:n_tr2], ht, g1_tr, g2_tr, gq_tr, gsq_tr,
            g_rng, L_g, beta_g, B_main, 0.0, 0.0, transport_mode=t_mode, alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=h_lv,
        )[0.05]
        lo, hi = c_main["lo"] * sc, c_main["hi"] * sc
        tq, th, tt = float(H_qcd[col]), float(H_hw7[col]), float(truth[col])
        ent = {"width_k2": float(hi - lo), "cov_k2": int(lo <= tt <= hi), "excl_pythia_Bmain": int(lo > tq), "excl_both_Bmain": int(lo > max(tq, th))}

        if oname == "mean_mass":
            ht1, hc1 = H32_all[:n_tr1, col] / sc, H32_all[n_tr1:, col] / sc
            rhs1 = (K1_tr[:nf1].T @ ht1[:nf1]) / nf1
            bo1, bw1 = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w1 = np.linalg.solve(G1_m + lam * P_id, rhs1)
                obj1 = float(np.mean((ht1[nf1:] - K1_tr[nf1:] @ w1) ** 2)) + float(np.var(K1q_tr @ w1, ddof=1)) / len(K1q_ce)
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
            ent["width_k1"] = float((c1["hi"] - c1["lo"]) * sc)
            ent["cov_k1"] = int(c1["lo"] * sc <= tt <= c1["hi"] * sc)

        if B_2d is not None:
            c_2d = certify_unified_k2(
                prior_m, X16[n_tr2:], hc, g1_ce, g2_ce, gq_ce, gsq_ce,
                X16[:n_tr2], ht, g1_tr, g2_tr, gq_tr, gsq_tr,
                g_rng, L_g, beta_g, B_2d, 0.0, 0.0, transport_mode=t_mode, alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=h_lv,
            )[0.05]
            lo2, hi2 = c_2d["lo"] * sc, c_2d["hi"] * sc
            ent["width_k2_B2D"] = float(hi2 - lo2)
            ent["excl_pythia_B2D"] = int(lo2 > tq)
            ent["excl_both_B2D"] = int(lo2 > max(tq, th))
        cert_res[oname] = ent
    return fw, tr, cert_res


def _job_part2_pt(job):
    """Point estimators across f_W scan (6 trials x 6 f_W = 36 jobs)."""
    fw, tr = job
    rng = np.random.default_rng(93000 + 199 * tr + int(round(fw * 1000)))
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    p_mc = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_mc[:N_CALLS]], Y1_nom[p_mc[:N_CALLS]]
    X16, Y16_1, Y16_2 = X_nom[p_mc[:N_CALLS // 2]], Y1_nom[p_mc[:N_CALLS // 2]], Y2_nom[p_mc[:N_CALLS // 2]]
    Y_obs = _sample_obs_shuffled("FW_SCAN", rng, f_w=fw)
    H_qcd, H_w = _G["truths"]["R1_Closure"], _G["truths"]["ZW_sig"]
    truth = (1.0 - fw) * H_qcd + fw * H_w
    H32, H16 = eval_H(X32), eval_H(X16)

    pt = {}
    w_of1, _ = run_omnifold_point_6d(Y_obs, X32, Y32, None, mode="k1", n_iter=6, epochs=14, seed=7700 + 29 * tr + int(round(fw * 100)))
    e = w_of1 @ H32
    pt["OmniFold_k1"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

    w_of2p, _ = run_omnifold_point_6d(Y_obs, X16, Y16_1, Y16_2, mode="k2_paired", n_iter=6, epochs=14, seed=8700 + 29 * tr + int(round(fw * 100)))
    e = w_of2p @ H16
    pt["OmniFold_k2_pairedStep2"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

    w_sm, _ = single_mm_kl_weights_6d(X32, Y32, Y_obs)
    e = (w_sm / np.sum(w_sm)) @ H32
    pt["SingleMM_KL_k1"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}

    w_pm, _ = paired_mm_kl_weights_6d(X16, Y16_1, Y16_2, Y_obs)
    e = (w_pm / np.sum(w_pm)) @ H16
    pt["PairedMM_KL_k2"] = {"W1": float(w1_binned(e[:10], truth[:10], BIN_EDGES)), "W_win": float(e[10]), "mean_mass": float(e[11])}
    gc.collect()
    return fw, tr, pt


def main():
    t0 = time.time()
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(np.float64), d_nom["Y1"].astype(np.float64), d_nom["Y2"].astype(np.float64)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)
    obs = {}
    for k, fn in [
        ("R1_Closure", "obs_closure_monash.npz"),
        ("R3_Herwig7", "obs_herwig7.npz"),
        ("ZW_sig", "obs_zw_signal.npz"),
    ]:
        d = np.load(BASE / f"prod_data/{fn}")
        obs[k] = {"X": d["X"].astype(np.float64), "Y": d["Y"].astype(np.float64)}
    truths = {k: eval_H(v["X"]).mean(0) for k, v in obs.items()}
    truths["R4_BoostedW_15pct"] = 0.85 * truths["R1_Closure"] + 0.15 * truths["ZW_sig"]
    payload = {"X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y, "obs": obs, "truths": truths}
    ctx = mp.get_context("spawn")

    # === STAGE 1: Part 2 Certification & Exclusion (20 trials x 6 f_W = 120 pure-NumPy jobs, ~40s!) ===
    fws = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15]
    print("=== STAGE 1: f_W Scan Certification & Exclusion (20 trials x 6 f_W) ===", flush=True)
    raw_c = {fw: [] for fw in fws}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        futs = [ex.submit(_job_part2_cert, (fw, tr)) for fw in fws for tr in range(20)]
        for f in as_completed(futs):
            fw, tr, cr = f.result()
            raw_c[fw].append(cr)
    print(f"  Stage 1 done in {time.time()-t0:.1f}s!", flush=True)

    # === STAGE 2: Part 3 Pareto & R4 Ablation (6 trials x 2 regimes = 12 jobs, ~2.5 min!) ===
    print("\n=== STAGE 2: Part 3 Pareto Sweeps & R4 Ablation (6 trials x 2 regimes) ===", flush=True)
    t2 = time.time()
    raw3 = {"R3_Herwig7": [], "R4_BoostedW_15pct": []}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        futs = [ex.submit(_job_part3, (r, tr)) for r in ("R3_Herwig7", "R4_BoostedW_15pct") for tr in range(6)]
        done = 0
        for f in as_completed(futs):
            rn, tr, out = f.result()
            raw3[rn].append(out)
            done += 1
            print(f"  [Part 3 progress: {done}/12, stage_t={time.time()-t2:.0f}s]", flush=True)

    pareto_summary = {}
    for rn in ("R3_Herwig7", "R4_BoostedW_15pct"):
        tr_vec = truths[rn]
        pareto_summary[rn] = {}
        for key in ("of_iter_k1", "of_iter_k2p", "mm_ls_k1", "mm_ls_k2"):
            pareto_summary[rn][key] = {}
            for hp in raw3[rn][0][key]:
                w1s = [x[key][hp]["W1"] for x in raw3[rn]]
                pareto_summary[rn][key][hp] = {
                    "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                    "mean_mass": agg_bias_var([x[key][hp]["mean_mass"] for x in raw3[rn]], float(tr_vec[11])),
                    "W_win": agg_bias_var([x[key][hp]["W_win"] for x in raw3[rn]], float(tr_vec[10])),
                }
        if rn == "R4_BoostedW_15pct":
            w1s = [x["r4_extra"]["PairedMM_vw0_k2"]["W1"] for x in raw3[rn]]
            pareto_summary[rn]["PairedMM_vw0_k2"] = {
                "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                "mean_mass": agg_bias_var([x["r4_extra"]["PairedMM_vw0_k2"]["mean_mass"] for x in raw3[rn]], float(tr_vec[11])),
                "W_win": agg_bias_var([x["r4_extra"]["PairedMM_vw0_k2"]["W_win"] for x in raw3[rn]], float(tr_vec[10])),
            }
        print(f"  [{rn}] OF_k1 W1: " + ", ".join(f"it{k}={v['W1_mean']:.3f}" for k, v in pareto_summary[rn]["of_iter_k1"].items()), flush=True)
        print(f"  [{rn}] OF_k2p W1: " + ", ".join(f"it{k}={v['W1_mean']:.3f}" for k, v in pareto_summary[rn]["of_iter_k2p"].items()), flush=True)
        print(f"  [{rn}] MM_k1 W1: " + ", ".join(f"ls{k}={v['W1_mean']:.3f}" for k, v in pareto_summary[rn]["mm_ls_k1"].items()), flush=True)
        print(f"  [{rn}] MM_k2 W1: " + ", ".join(f"ls{k}={v['W1_mean']:.3f}" for k, v in pareto_summary[rn]["mm_ls_k2"].items()), flush=True)

    # Save checkpoint immediately!
    ckpt1 = BASE / "results_real_cpp_k2/real_cpp_profli_part3_and_cert.json"
    ckpt1.write_text(json.dumps({"pareto_and_r4_ablation_6tr": pareto_summary}, indent=2), encoding="utf-8")

    # === STAGE 3: Part 2 Point Estimators across f_W (6 trials x 6 f_W = 36 jobs, ~3.5 min!) ===
    print("\n=== STAGE 3: f_W Scan Point Estimators (6 trials x 6 f_W = 36 jobs) ===", flush=True)
    t3 = time.time()
    raw_p = {fw: [] for fw in fws}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        futs = [ex.submit(_job_part2_pt, (fw, tr)) for fw in fws for tr in range(6)]
        done = 0
        for f in as_completed(futs):
            fw, tr, pr = f.result()
            raw_p[fw].append(pr)
            done += 1
            if done % 12 == 0 or done == 36:
                print(f"  [Part 2 pt progress: {done}/36, stage_t={time.time()-t3:.0f}s]", flush=True)

    fw_summary = {}
    for fw in fws:
        key = f"fW_{int(round(fw*100)):02d}pct"
        tr_vec = (1.0 - fw) * truths["R1_Closure"] + fw * truths["ZW_sig"]
        pt_agg = {}
        for m in ("OmniFold_k1", "OmniFold_k2_pairedStep2", "SingleMM_KL_k1", "PairedMM_KL_k2"):
            w1s = [p[m]["W1"] for p in raw_p[fw]]
            pt_agg[m] = {
                "W1_mean": float(np.mean(w1s)), "W1_sd": float(np.std(w1s, ddof=1)),
                "mean_mass": agg_bias_var([p[m]["mean_mass"] for p in raw_p[fw]], float(tr_vec[11])),
                "W_win": agg_bias_var([p[m]["W_win"] for p in raw_p[fw]], float(tr_vec[10])),
            }
        cert_agg = {}
        for oname in ("mean_mass", "W_1D_step", "W_2D_mSD_smooth", "W_2D_smooth"):
            cs = [x[oname] for x in raw_c[fw]]
            ent = {
                "width_k2": float(np.mean([c["width_k2"] for c in cs])),
                "cov_k2_of_20": int(sum(c["cov_k2"] for c in cs)),
                "excl_pythia_Bmain_of_20": int(sum(c["excl_pythia_Bmain"] for c in cs)),
                "excl_both_Bmain_of_20": int(sum(c["excl_both_Bmain"] for c in cs)),
            }
            if "width_k1" in cs[0]:
                wk1, wk2 = float(np.mean([c["width_k1"] for c in cs])), ent["width_k2"]
                ent["width_k1"] = wk1
                ent["rel_gain_pct"] = float(100.0 * (wk1 - wk2) / wk1)
                ent["cov_k1_of_20"] = int(sum(c["cov_k1"] for c in cs))
            if "width_k2_B2D" in cs[0]:
                ent["width_k2_B2D"] = float(np.mean([c["width_k2_B2D"] for c in cs]))
                ent["excl_pythia_B2D_of_20"] = int(sum(c["excl_pythia_B2D"] for c in cs))
                ent["excl_both_B2D_of_20"] = int(sum(c["excl_both_B2D"] for c in cs))
            cert_agg[oname] = ent
        fw_summary[key] = {"f_W": fw, "point_6tr": pt_agg, "cert_20tr": cert_agg}
        mm_c, w2_c, w1_c = cert_agg["mean_mass"], cert_agg["W_2D_mSD_smooth"], cert_agg["W_1D_step"]
        print(f"  [{key}] W1: OF_k1={pt_agg['OmniFold_k1']['W1_mean']:.3f}, OF_k2p={pt_agg['OmniFold_k2_pairedStep2']['W1_mean']:.3f}, "
              f"SM={pt_agg['SingleMM_KL_k1']['W1_mean']:.3f}, PM={pt_agg['PairedMM_KL_k2']['W1_mean']:.3f} | "
              f"mCI: {mm_c['width_k1']:.2f}->{mm_c['width_k2']:.2f} (-{mm_c['rel_gain_pct']:.1f}%) | "
              f"W2D_mSD B=.376(Py/Both)={w2_c['excl_pythia_Bmain_of_20']}/{w2_c['excl_both_Bmain_of_20']}, "
              f"B2D={w2_c['excl_pythia_B2D_of_20']}/{w2_c['excl_both_B2D_of_20']} | "
              f"W1D B=.376={w1_c['excl_pythia_Bmain_of_20']}/{w1_c['excl_both_Bmain_of_20']}", flush=True)

    out_p = BASE / "results_real_cpp_k2/real_cpp_profli_part2_3.json"
    out_p.write_text(json.dumps({
        "part2_fw_signal_scan": fw_summary,
        "part3_pareto_and_r4_ablation_6tr": pareto_summary,
        "wall_time_s": float(time.time() - t0),
    }, indent=2), encoding="utf-8")
    print(f"\nALL DONE! SAVED -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
