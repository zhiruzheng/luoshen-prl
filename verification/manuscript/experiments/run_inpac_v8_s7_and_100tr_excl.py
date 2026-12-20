# -*- coding: utf-8 -*-
"""V8 Pre-Submission Cross-Table & 100-Trial Unified-Seed Exclusion Closure (~15s on INPAC):
  1. Exact prespecified zero-slack chi^2 (6D additive spline, identical to Table S10) on E[m]
     (B=0.376 and B_2D=0.215) and E[m_SD] (B=0.376 and B_2D=0.180) across the exact 20-trial
     Table S10 seed stream (88000 + 137*tr), eliminating the legacy chi2_nonneg+tensor2D
     inflation (8.50 / 9.67 GeV) in Table S7's bottom two moment rows.
  2. Unified-seed 100-trial R4 (15% W) exclusion & R1/R3 null-coverage benchmark at B=0.376
     (seed = 100000 + 137*tr, tr=0..99) comparing k=1 (32kx1), split FLCI (32kx1), and k=2
     (16kx2) across m_J, m_SD, W_1D_step, W_1D_mSD_smooth, W_2D_smooth, and h_2D (both
     unified zero-slack chi^2 and nonnegative-chi^2 LQM + 2D interaction basis), cutting
     binomial Monte-Carlo SE from ~11% (20 trials) to <=4.5% (100 trials).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parent
for _p in (_REPO_ROOT / "src", _EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
)
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs
from run_inpac_v3_final_audit import tensor_2d_feats

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
OUT_JSON = BASE / "results_real_cpp_k2" / "real_cpp_v8_s7_and_100tr_excl.json"

_G: dict = {}


def _init_w(payload: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(payload)


def _job_s7_moments(tr: int) -> dict:
    """Exact Table S10 protocol (seed = 88000 + 137*tr + obs_hash) evaluated at both B=0.376 and B_2D."""
    X_nom, Y1_nom, Y2_nom, sd_y = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"], _G["sd_y"]
    Y_r4, Y_r1, Y_r3 = _G["Y_r4_s10"], _G["Y_r1"], _G["Y_r3"]

    n_tr, n_tr_q = 4000, 3000
    res = {}
    for oname, b2d in (("mean_mSD", 0.180), ("mean_mass", 0.215)):
        rng = np.random.default_rng(88000 + 137 * tr + (sum(ord(c) for c in oname) % 991))
        p_nom = rng.permutation(len(X_nom))
        idx32 = p_nom[:32000]
        idx16 = idx32[:16000]
        X16, Y16_1, Y16_2 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]
        Yq_r4 = Y_r4[rng.permutation(len(Y_r4))]
        rng_n = np.random.default_rng(40000 + tr)
        Yq_r1 = Y_r1[rng_n.choice(len(Y_r1), size=12000, replace=False)]
        Yq_r3 = Y_r3[rng_n.choice(len(Y_r3), size=12000, replace=False)]

        fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr], sd_y=sd_y)
        A0_1t, A1_1t, A2_1t = fam.design_mats(Y16_1[:n_tr], True)
        A0_2t, _, _ = fam.design_mats(Y16_2[:n_tr], False)
        A0_1c, _, _ = fam.design_mats(Y16_1[n_tr:], False)
        A0_2c, _, _ = fam.design_mats(Y16_2[n_tr:], False)
        gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

        h16, sc, _ = eval_obs(X16, oname)
        ent = {}
        for scen, Yq in (("R4", Yq_r4), ("R1", Yq_r1), ("R3", Yq_r3)):
            A0_qt, A1_qt, _ = fam.design_mats(Yq[:n_tr_q], True)
            A0_qc, A1_qc, _ = fam.design_mats(Yq[n_tr_q:], True)
            for btag, Bv in (("B376", 0.376), ("B2D", b2d)):
                if scen != "R4" and btag == "B2D":
                    continue
                br = fam.fit_paired_bridge(
                    h16[:n_tr], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                    B=Bv, eps1=0.0, eps2=0.0, transport_mode="auto",
                    m_cert=12000, nQ_cert=9000, alpha=0.05,
                )
                g1t, g2t = A0_1t @ br["w"], A0_2t @ br["w"]
                g1c, g2c = A0_1c @ br["w"], A0_2c @ br["w"]
                gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br["w"])
                gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br["w"])
                c2 = certify_unified_k2(
                    "chi2_zeroslack", X16[n_tr:], h16[n_tr:], g1c, g2c, gqc, gsq_c,
                    X16[:n_tr], h16[:n_tr], g1t, g2t, gqt, gsq_t,
                    br["g_range"], br["L_g"], br["beta_g"], Bv, 0.0, 0.0,
                    transport_mode=br["mode"], alphas=(0.05, 0.10), h_bounds=(0.0, 1.0),
                )
                ent[f"{scen}_{btag}"] = {
                    "lo": c2[0.05]["lo"] * sc,
                    "hi": c2[0.05]["hi"] * sc,
                    "w": c2[0.05]["width"] * sc,
                    "lo_1s": c2[0.10]["lo"] * sc,
                }
        res[oname] = ent
    return res


def _job_100tr_unified(tr: int) -> dict:
    """Single unified seed stream across all 100 trials for R4 exclusion & R1/R3 null coverage."""
    X_nom, Y1_nom, Y2_nom, sd_y = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"], _G["sd_y"]
    Y_r1, Y_r3, Y_zw = _G["Y_r1"], _G["Y_r3"], _G["Y_zw"]
    B_val = 0.376

    rng = np.random.default_rng(100000 + 137 * tr)
    p_nom = rng.permutation(len(X_nom))
    idx32 = p_nom[:32000]
    idx16 = idx32[:16000]
    X32, Y32 = X_nom[idx32], Y1_nom[idx32]
    X16, Y16_1, Y16_2 = X_nom[idx16], Y1_nom[idx16], Y2_nom[idx16]

    # Fresh 12,000-event R4 (15% W), R1, and R3 observation draws on the unified trial RNG
    iq4 = rng.choice(len(Y_r1), size=10200, replace=False)
    iw4 = rng.choice(len(Y_zw), size=1800, replace=False)
    Yq_r4 = np.vstack([Y_r1[iq4], Y_zw[iw4]])[rng.permutation(12000)]
    Yq_r1 = Y_r1[rng.choice(len(Y_r1), size=12000, replace=False)]
    Yq_r3 = Y_r3[rng.choice(len(Y_r3), size=12000, replace=False)]

    n_tr2, n_tr1, n_tr_q = 4000, 8000, 3000
    fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr2], sd_y=sd_y)
    A0_1t, A1_1t, A2_1t = fam.design_mats(Y16_1[:n_tr2], True)
    A0_2t, _, _ = fam.design_mats(Y16_2[:n_tr2], False)
    A0_1c, _, _ = fam.design_mats(Y16_1[n_tr2:], False)
    A0_2c, _, _ = fam.design_mats(Y16_2[n_tr2:], False)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = fam.design_mats(Y32[:n_tr1], True)
    A0_s1c, _, _ = fam.design_mats(Y32[n_tr1:], False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)

    # Precompute 2D interaction basis matrices for h_2D nonnegative-chi^2 LQM check
    T1t, T2t = tensor_2d_feats(Y16_1[:n_tr2]), tensor_2d_feats(Y16_2[:n_tr2])
    T1c, T2c = tensor_2d_feats(Y16_1[n_tr2:]), tensor_2d_feats(Y16_2[n_tr2:])
    Phi1t, Phi2t = np.hstack([A0_1t, T1t]), np.hstack([A0_2t, T2t])
    Phi1c, Phi2c = np.hstack([A0_1c, T1c]), np.hstack([A0_2c, T2c])
    nf = int(0.70 * n_tr2)
    Gf = 0.5 * (Phi1t[:nf].T @ Phi2t[:nf] + Phi2t[:nf].T @ Phi1t[:nf]) / nf
    ev, U = np.linalg.eigh(Gf)
    Gpsd = (U * np.maximum(ev, 0.0)) @ U.T
    p_tot, p_add = Phi1t.shape[1], A0_1t.shape[1]

    obs_names = ["mean_mass", "mean_mSD", "W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth"]
    out = {}
    for scen, Yq in (("R4", Yq_r4), ("R1", Yq_r1), ("R3", Yq_r3)):
        A0_qt, A1_qt, _ = fam.design_mats(Yq[:n_tr_q], True)
        A0_qc, A1_qc, _ = fam.design_mats(Yq[n_tr_q:], True)
        z0t, z0c = np.zeros(n_tr_q), np.zeros(12000 - n_tr_q)
        out[scen] = {}
        for oname in obs_names:
            h16, sc, _ = eval_obs(X16, oname)
            h32, _, _ = eval_obs(X32, oname)
            br2 = fam.fit_paired_bridge(
                h16[:n_tr2], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                B=B_val, eps1=0.0, eps2=0.0, transport_mode="zero",
                m_cert=12000, nQ_cert=9000, alpha=0.05,
            )
            g1t, g2t = A0_1t @ br2["w"], A0_2t @ br2["w"]
            g1c, g2c = A0_1c @ br2["w"], A0_2c @ br2["w"]
            gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
            gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
            c2 = certify_unified_k2(
                "chi2_zeroslack", X16[n_tr2:], h16[n_tr2:], g1c, g2c, gqc, gsq_c,
                X16[:n_tr2], h16[:n_tr2], g1t, g2t, gqt, gsq_t,
                br2["g_range"], 0.0, 0.0, B_val, 0.0, 0.0,
                transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]

            if scen == "R4":
                br1 = fam.fit_s1_bridge(
                    h32[:n_tr1], A0_s1t, A0_qt, A1_qt, gram_k1,
                    B=B_val, eps1=0.0, eps2=0.0, transport_mode="zero",
                    m_cert=24000, nQ_cert=9000, alpha=0.05,
                )
                gs1t, gs1c = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
                gq1t, gsq1_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
                gq1c, gsq1_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
                c1 = certify_archival_s1_coupled(
                    "chi2_zeroslack", h32[n_tr1:], gs1c, gq1c, gsq1_c,
                    h32[:n_tr1], gs1t, gq1t, gsq1_t,
                    br1["g_range"], 0.0, 0.0, B_val, 0.0, 0.0,
                    transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
                )[0.05]
                r_c1 = h32[n_tr1:] - gs1c
                est_sp = float(np.mean(gq1c) + np.mean(r_c1))
                se_sp = float(np.sqrt(np.var(gq1c, ddof=1) / len(gq1c) + np.var(r_c1, ddof=1) / len(r_c1)))
                hw_sp = ak_cv(B_val * float(np.std(r_c1, ddof=1)) / max(se_sp, 1e-12), 0.05) * se_sp
                out[scen][oname] = {
                    "k2": (c2["lo"] * sc, c2["hi"] * sc),
                    "k1": (c1["lo"] * sc, c1["hi"] * sc),
                    "fl": (max(0.0, est_sp - hw_sp) * sc, min(1.0, est_sp + hw_sp) * sc),
                }
            else:
                out[scen][oname] = {"k2": (c2["lo"] * sc, c2["hi"] * sc)}

            if oname == "W_2D_mSD_smooth":
                Phiqt = np.hstack([A0_qt, tensor_2d_feats(Yq[:n_tr_q])])
                Phiqc = np.hstack([A0_qc, tensor_2d_feats(Yq[n_tr_q:])])
                rhs_f = 0.5 * (Phi1t[:nf] + Phi2t[:nf]).T @ h16[:nf] / nf
                bs, bw = np.inf, None
                for lam in (1e-4, 5e-4, 2e-3, 1e-2, 5e-2):
                    P_mat = np.eye(p_tot) * lam
                    P_mat[0, 0] = 1e-10
                    P_mat[p_add:, p_add:] *= 2.5
                    w = np.linalg.solve(Gpsd + P_mat, rhs_f)
                    r1v, r2v = h16[nf:n_tr2] - Phi1t[nf:] @ w, h16[nf:n_tr2] - Phi2t[nf:] @ w
                    vh = max(float(np.mean(r1v * r2v) - np.mean(0.5 * (r1v + r2v)) ** 2), 1e-8)
                    vq = float(np.var(Phiqt @ w, ddof=1))
                    gl, gh = fam.exact_bounds(w[:p_add])[0]
                    tl1 = float(np.sum(np.abs(w[p_add:])))
                    rg = (gh + tl1) - (gl - tl1)
                    sc_v = B_val * np.sqrt(vh) + 1.96 * np.sqrt(vq / 9000.0 + vh / 12000.0) + 0.002 * rg
                    if sc_v < bs:
                        bs, bw = sc_v, w
                gl, gh = fam.exact_bounds(bw[:p_add])[0]
                tl1 = float(np.sum(np.abs(bw[p_add:])))
                gr_nn = (float(gl - tl1), float(gh + tl1))
                cnn = certify_unified_k2(
                    "chi2_nonneg", X16[n_tr2:], h16[n_tr2:], Phi1c @ bw, Phi2c @ bw, Phiqc @ bw, z0c,
                    X16[:n_tr2], h16[:n_tr2], Phi1t @ bw, Phi2t @ bw, Phiqt @ bw, z0t,
                    gr_nn, 0.0, 0.0, B_val, 0.0, 0.0,
                    transport_mode="zero", alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=None,
                )[0.05]
                out[scen]["W_2D_mSD_nonneg2D"] = {"k2": (cnn["lo"], cnn["hi"])}
    return out


def main() -> None:
    t0 = time.time()
    d_nom = np.load(BASE / "prod_data/nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)
    d_r1 = np.load(BASE / "prod_data/obs_closure_monash.npz")
    d_r3 = np.load(BASE / "prod_data/obs_herwig7.npz")
    d_zw = np.load(BASE / "prod_data/obs_zw_signal.npz")
    X_r1, Y_r1 = d_r1["X"].astype(float), d_r1["Y"].astype(float)
    X_r3, Y_r3 = d_r3["X"].astype(float), d_r3["Y"].astype(float)
    X_zw, Y_zw = d_zw["X"].astype(float), d_zw["Y"].astype(float)

    # Exact Table S10 R4 fixed pool (seed 777, 10200 Py8 + 1800 ZW)
    rng_s10 = np.random.default_rng(777)
    iq_s10 = rng_s10.choice(len(Y_r1), size=10200, replace=False)
    iw_s10 = rng_s10.choice(len(Y_zw), size=1800, replace=False)
    X_r4_s10 = np.vstack([X_r1[iq_s10], X_zw[iw_s10]])
    Y_r4_s10 = np.vstack([Y_r1[iq_s10], Y_zw[iw_s10]])

    payload = {
        "X_nom": X_nom, "Y1_nom": Y1_nom, "Y2_nom": Y2_nom, "sd_y": sd_y,
        "Y_r1": Y_r1, "Y_r3": Y_r3, "Y_zw": Y_zw, "Y_r4_s10": Y_r4_s10,
    }

    ctx = mp.get_context("spawn")
    part1_only = "--part1-only" in sys.argv
    with ProcessPoolExecutor(max_workers=20, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        s7_rows = list(ex.map(_job_s7_moments, range(20)))
        u100_rows = [] if part1_only else list(ex.map(_job_100tr_unified, range(100)))

    # Summarize Part 1 (Table S7 prespecified zero-slack chi^2 moment rows)
    s7_summary = {}
    for oname, b2d in (("mean_mSD", 0.180), ("mean_mass", 0.215)):
        _, sc, _ = eval_obs(X_r1[:5], oname)
        th_py8 = float(np.mean(eval_obs(X_r1, oname)[0]) * sc)
        th_hw7 = float(np.mean(eval_obs(X_r3, oname)[0]) * sc)
        th_r4 = float(np.mean(eval_obs(X_r4_s10, oname)[0]) * sc)
        r376 = [r[oname]["R4_B376"] for r in s7_rows]
        r2d = [r[oname]["R4_B2D"] for r in s7_rows]
        r1n = [r[oname]["R1_B376"] for r in s7_rows]
        r3n = [r[oname]["R3_B376"] for r in s7_rows]
        w376 = float(np.mean([x["w"] for x in r376]))
        w2d = float(np.mean([x["w"] for x in r2d]))
        s7_summary[oname] = {
            "truth_py8": th_py8, "truth_hw7": th_hw7, "truth_r4": th_r4,
            "B_main": 0.376, "B_2D": b2d,
            "width_B376": w376,
            "excl_py8_B376": sum(int(th_py8 < x["lo"] or th_py8 > x["hi"]) for x in r376),
            "excl_py8_1s_B376": sum(int(x["lo_1s"] > th_py8) for x in r376),
            "excl_both_B376": sum(int((th_py8 < x["lo"] or th_py8 > x["hi"]) and (th_hw7 < x["lo"] or th_hw7 > x["hi"])) for x in r376),
            "width_B2D": w2d,
            "excl_py8_B2D": sum(int(th_py8 < x["lo"] or th_py8 > x["hi"]) for x in r2d),
            "excl_both_B2D": sum(int((th_py8 < x["lo"] or th_py8 > x["hi"]) and (th_hw7 < x["lo"] or th_hw7 > x["hi"])) for x in r2d),
            "implied_slope_dW_dB": float((w376 - w2d) / (0.376 - b2d)),
            "null_cov_R1_B376": sum(int(x["lo"] <= th_py8 <= x["hi"]) for x in r1n),
            "null_cov_R3_B376": sum(int(x["lo"] <= th_hw7 <= x["hi"]) for x in r3n),
        }

    # Summarize Part 2 (100-trial unified-seed R4 exclusion & R1/R3 null coverage)
    if part1_only and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        u100_summary = prev["unified_100trial_R4_exclusion_B0376"]
    else:
        u100_summary = {}
        all_keys = ["mean_mass", "mean_mSD", "W_1D_step", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth", "W_2D_mSD_nonneg2D"]
        for k in all_keys:
            base_on = "W_2D_mSD_smooth" if k == "W_2D_mSD_nonneg2D" else k
            _, sc, _ = eval_obs(X_r1[:5], base_on)
            th_py8 = float(np.mean(eval_obs(X_r1, base_on)[0]) * sc)
            th_hw7 = float(np.mean(eval_obs(X_r3, base_on)[0]) * sc)
            th_r4 = 0.85 * th_py8 + 0.15 * float(np.mean(eval_obs(X_zw, base_on)[0]) * sc)

            def _ex(lo_hi, tval):
                return int(tval < lo_hi[0] or tval > lo_hi[1])

            r4s = [r["R4"][k] for r in u100_rows]
            r1s = [r["R1"][k] for r in u100_rows]
            r3s = [r["R3"][k] for r in u100_rows]
            ent = {
                "truth_py8": th_py8, "truth_hw7": th_hw7, "truth_r4": th_r4,
                "w_k2_mean": float(np.mean([x["k2"][1] - x["k2"][0] for x in r4s])),
                "excl_py8_k2_of_100": sum(_ex(x["k2"], th_py8) for x in r4s),
                "excl_both_k2_of_100": sum(int(_ex(x["k2"], th_py8) and _ex(x["k2"], th_hw7)) for x in r4s),
                "null_cov_R1_k2_of_100": sum(int(x["k2"][0] <= th_py8 <= x["k2"][1]) for x in r1s),
                "null_cov_R3_k2_of_100": sum(int(x["k2"][0] <= th_hw7 <= x["k2"][1]) for x in r3s),
            }
            if "k1" in r4s[0]:
                ent.update({
                    "w_k1_mean": float(np.mean([x["k1"][1] - x["k1"][0] for x in r4s])),
                    "w_fl_mean": float(np.mean([x["fl"][1] - x["fl"][0] for x in r4s])),
                    "excl_py8_k1_of_100": sum(_ex(x["k1"], th_py8) for x in r4s),
                    "excl_py8_fl_of_100": sum(_ex(x["fl"], th_py8) for x in r4s),
                    "excl_both_k1_of_100": sum(int(_ex(x["k1"], th_py8) and _ex(x["k1"], th_hw7)) for x in r4s),
                    "excl_both_fl_of_100": sum(int(_ex(x["fl"], th_py8) and _ex(x["fl"], th_hw7)) for x in r4s),
                })
            u100_summary[k] = ent

    out_all = {
        "meta": {"wall_s": round(time.time() - t0, 2), "n_trials_unified": 100},
        "s7_prespecified_zeroslack_moments_20tr": s7_summary,
        "unified_100trial_R4_exclusion_B0376": u100_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(json.dumps(out_all, indent=2), flush=True)


if __name__ == "__main__":
    main()
