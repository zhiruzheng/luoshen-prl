# -*- coding: utf-8 -*-
"""Exact f_W in {0%, 1%, 2%, 5%, 10%, 15%} certification & exclusion scan using
nonnegative-weight chi^2 LQM (`chi2_nonneg`) with 2D interaction bridge basis on W-tagger
observables and zero-slack chi^2 on mean_mass (`real_cpp_fw_cert_exact.json`).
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
from run_inpac_v3_final_audit import eval_excl_funcs, tensor_2d_feats

_G: dict = {}


def _init_w(payload: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(payload)


def run_one(job: tuple[float, int]) -> tuple[float, int, dict]:
    fw, tr = job
    X_nom, Y1_nom, Y2_nom = _G["X_nom"], _G["Y1_nom"], _G["Y2_nom"]
    sd_y = _G["sd_y"]
    Yq_arr, Yw_arr = _G["Yq_arr"], _G["Yw_arr"]
    tr_q, tr_hw, tr_w = _G["tr_q"], _G["tr_hw"], _G["tr_w"]

    rng = np.random.default_rng(55000 + 211 * tr + int(round(fw * 1000)))
    p_nom = rng.permutation(len(X_nom))
    X32, Y32 = X_nom[p_nom[:32000]], Y1_nom[p_nom[:32000]]
    X16, Y1_16, Y2_16 = X_nom[p_nom[:16000]], Y1_nom[p_nom[:16000]], Y2_nom[p_nom[:16000]]
    nw = int(round(fw * 12000))
    nq = 12000 - nw
    iq = rng.choice(len(Yq_arr), size=nq, replace=(nq > len(Yq_arr)))
    if nw > 0:
        iw = rng.choice(len(Yw_arr), size=nw, replace=(nw > len(Yw_arr)))
        Ym = np.vstack([Yq_arr[iq], Yw_arr[iw]])
        Yq = Ym[rng.permutation(len(Ym))]
    else:
        Yq = Yq_arr[iq]

    n_tr2, n_tr1, nQ_tr = 4000, 8000, 3000
    fam = C2FlatAdditiveSpline.create(Y1_16[:n_tr2], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    A1t, _, _ = fam.design_mats(Y1_16[:n_tr2], False)
    A2t, _, _ = fam.design_mats(Y2_16[:n_tr2], False)
    A1c, _, _ = fam.design_mats(Y1_16[n_tr2:], False)
    A2c, _, _ = fam.design_mats(Y2_16[n_tr2:], False)
    F1_tr = np.hstack([A1t, tensor_2d_feats(Y1_16[:n_tr2])])
    F2_tr = np.hstack([A2t, tensor_2d_feats(Y2_16[:n_tr2])])
    F1_ce = np.hstack([A1c, tensor_2d_feats(Y1_16[n_tr2:])])
    F2_ce = np.hstack([A2c, tensor_2d_feats(Y2_16[n_tr2:])])
    Fq_tr = np.hstack([fam.design_mats(Yq[:nQ_tr], False)[0], tensor_2d_feats(Yq[:nQ_tr])])
    Fq_ce = np.hstack([fam.design_mats(Yq[nQ_tr:], False)[0], tensor_2d_feats(Yq[nQ_tr:])])
    n_sp = A1t.shape[1]
    nf = int(0.65 * n_tr2)
    Gcr = 0.5 * (F1_tr[:nf].T @ F2_tr[:nf] + F2_tr[:nf].T @ F1_tr[:nf]) / nf
    ev, ec = np.linalg.eigh(Gcr)
    Gpsd = (ec * np.maximum(ev, 0.0)) @ ec.T

    fam1 = C2FlatAdditiveSpline.create(Y32[:n_tr1], n_inner_per_dim=(14, 5, 8, 8, 6, 4), sd_y=sd_y)
    K1t, _, _ = fam1.design_mats(Y32[:n_tr1], False)
    K1c, _, _ = fam1.design_mats(Y32[n_tr1:], False)
    K1qt, _, _ = fam1.design_mats(Yq[:nQ_tr], False)
    K1qc, _, _ = fam1.design_mats(Yq[nQ_tr:], False)
    nf1 = int(0.65 * n_tr1)
    G1 = (K1t[:nf1].T @ K1t[:nf1]) / nf1

    H16_t, H16_c = eval_excl_funcs(X16[:n_tr2]), eval_excl_funcs(X16[n_tr2:])
    H32_t, H32_c = eval_excl_funcs(X32[:n_tr1]), eval_excl_funcs(X32[n_tr1:])
    z0t, z0c = np.zeros(nQ_tr), np.zeros(12000 - nQ_tr)

    out = {}
    for fname, B_main, B_2d, sc in [
        ("mean_mass", 0.465, None, 160.0),
        ("W_1D_step", 0.376, 0.180, 1.0),
        ("W_2D_mSD_smooth", 0.376, 0.185, 1.0),
        ("W_2D_smooth", 0.376, 0.180, 1.0),
    ]:
        ht, hc = H16_t[fname], H16_c[fname]
        h_lv = (0.0, 1.0) if fname == "W_1D_step" else None
        if fname == "mean_mass":
            rhs = 0.5 * (A1t[:nf].T @ ht[:nf] + A2t[:nf].T @ ht[:nf]) / nf
            G2a = 0.5 * (A1t[:nf].T @ A2t[:nf] + A2t[:nf].T @ A1t[:nf]) / nf
            eva, eca = np.linalg.eigh(G2a)
            G2p = (eca * np.maximum(eva, 0.0)) @ eca.T
            Aqt, Aqc = fam.design_mats(Yq[:nQ_tr], False)[0], fam.design_mats(Yq[nQ_tr:], False)[0]
            bo, bw = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w = np.linalg.solve(G2p + lam * np.eye(n_sp), rhs)
                r1v, r2v = ht[nf:] - A1t[nf:] @ w, ht[nf:] - A2t[nf:] @ w
                sdr = np.sqrt(max(0.0, np.mean((r1v - r1v.mean()) * (r2v - r2v.mean()))))
                gq = Aqt @ w
                rg = float(max((A1t[nf:] @ w).max(), gq.max()) - min((A1t[nf:] @ w).min(), gq.min()))
                obj = B_main * sdr + 2.5 * np.sqrt(np.var(gq) / 9000.0 + np.var(r1v) / 12000.0) + 0.002 * rg
                if obj < bo:
                    bo, bw = obj, w
            g_rng, _, _ = fam.exact_bounds(bw)
            c2 = certify_unified_k2(
                "chi2_zeroslack", X16[n_tr2:], hc, A1c @ bw, A2c @ bw, Aqc @ bw, z0c,
                X16[:n_tr2], ht, A1t @ bw, A2t @ bw, Aqt @ bw, z0t,
                g_rng, 0.0, 0.0, B_main, 0.0, 0.0, "zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]
            ht1, hc1 = H32_t[fname], H32_c[fname]
            rhs1 = (K1t[:nf1].T @ ht1[:nf1]) / nf1
            bo1, bw1 = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w1 = np.linalg.solve(G1 + lam * np.eye(n_sp), rhs1)
                r1v = ht1[nf1:] - K1t[nf1:] @ w1
                gq = K1qt @ w1
                rg = float(max((K1t[nf1:] @ w1).max(), gq.max()) - min((K1t[nf1:] @ w1).min(), gq.min()))
                obj = B_main * np.std(r1v) + 2.5 * np.sqrt(np.var(gq) / 9000.0 + np.var(r1v) / 24000.0) + 0.002 * rg
                if obj < bo1:
                    bo1, bw1 = obj, w1
            gr1, _, _ = fam1.exact_bounds(bw1)
            c1 = certify_archival_s1_coupled(
                "chi2_zeroslack", hc1, K1c @ bw1, K1qc @ bw1, z0c,
                ht1, K1t @ bw1, K1qt @ bw1, z0t,
                gr1, 0.0, 0.0, B_main, 0.0, 0.0, "zero", alphas=(0.05,), h_bounds=(0.0, 1.0),
            )[0.05]
            tt = (1.0 - fw) * tr_q[fname] + fw * tr_w[fname]
            out[fname] = {
                "w_k1": float((c1["hi"] - c1["lo"]) * sc),
                "w_k2": float((c2["hi"] - c2["lo"]) * sc),
                "cov_k1": int(c1["lo"] <= tt <= c1["hi"]),
                "cov_k2": int(c2["lo"] <= tt <= c2["hi"]),
            }
        else:
            rhs = 0.5 * (F1_tr[:nf].T @ ht[:nf] + F2_tr[:nf].T @ ht[:nf]) / nf
            bo, bw = 1e18, None
            for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                w = np.linalg.solve(Gpsd + lam * np.eye(Gpsd.shape[0]), rhs)
                g1v, g2v = F1_tr[nf:] @ w, F2_tr[nf:] @ w
                r1v, r2v = ht[nf:] - g1v, ht[nf:] - g2v
                sdr = np.sqrt(max(0.0, np.mean((r1v - r1v.mean()) * (r2v - r2v.mean()))))
                gq = Fq_tr @ w
                rg = float(max(g1v.max(), gq.max()) - min(g1v.min(), gq.min()))
                obj = B_main * sdr + 2.5 * np.sqrt(np.var(gq) / 9000.0 + np.var(r1v) / 12000.0) + 0.002 * rg
                if obj < bo:
                    bo, bw = obj, w
            sp_rng, _, _ = fam.exact_bounds(bw[:n_sp])
            w_tn = bw[n_sp:]
            g_rng = (sp_rng[0] + float(np.sum(np.minimum(w_tn, 0.0))), sp_rng[1] + float(np.sum(np.maximum(w_tn, 0.0))))
            g1t, g2t, g1c, g2c = F1_tr @ bw, F2_tr @ bw, F1_ce @ bw, F2_ce @ bw
            gqt, gqc = Fq_tr @ bw, Fq_ce @ bw
            c6 = certify_unified_k2(
                "chi2_nonneg", X16[n_tr2:], hc, g1c, g2c, gqc, z0c, X16[:n_tr2], ht, g1t, g2t, gqt, z0t,
                g_rng, 0.0, 0.0, B_main, 0.0, 0.0, "zero", alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=h_lv,
            )[0.05]
            c2d = certify_unified_k2(
                "chi2_nonneg", X16[n_tr2:], hc, g1c, g2c, gqc, z0c, X16[:n_tr2], ht, g1t, g2t, gqt, z0t,
                g_rng, 0.0, 0.0, B_2d, 0.0, 0.0, "zero", alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=h_lv,
            )[0.05]
            tq, th = tr_q[fname], tr_hw[fname]
            tt = (1.0 - fw) * tq + fw * tr_w[fname]
            out[fname] = {
                "w_B376": float(c6["hi"] - c6["lo"]),
                "cov_B376": int(c6["lo"] <= tt <= c6["hi"]),
                "excl_py_B376": int(c6["lo"] > tq),
                "excl_both_B376": int(c6["lo"] > max(tq, th)),
                "w_B2D": float(c2d["hi"] - c2d["lo"]),
                "excl_py_B2D": int(c2d["lo"] > tq),
                "excl_both_B2D": int(c2d["lo"] > max(tq, th)),
            }
    return fw, tr, out


def main() -> None:
    t0 = time.time()
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
    d_nom = np.load(base / "prod_data/nom_monash_k2.npz")
    X_nom, Y1_nom, Y2_nom = d_nom["X"].astype(float), d_nom["Y1"].astype(float), d_nom["Y2"].astype(float)
    sd_y = np.maximum(np.std(Y1_nom, axis=0, ddof=1), 1e-6)
    Yq_p = np.load(base / "prod_data/obs_closure_monash.npz")
    Yhw_p = np.load(base / "prod_data/obs_herwig7.npz")
    Yw_p = np.load(base / "prod_data/obs_zw_signal.npz")
    Hq = eval_excl_funcs(Yq_p["X"].astype(float))
    Hhw = eval_excl_funcs(Yhw_p["X"].astype(float))
    Hw = eval_excl_funcs(Yw_p["X"].astype(float))
    payload = {
        "X_nom": X_nom,
        "Y1_nom": Y1_nom,
        "Y2_nom": Y2_nom,
        "sd_y": sd_y,
        "Yq_arr": Yq_p["Y"].astype(float),
        "Yw_arr": Yw_p["Y"].astype(float),
        "tr_q": {k: float(v.mean()) for k, v in Hq.items()},
        "tr_hw": {k: float(v.mean()) for k, v in Hhw.items()},
        "tr_w": {k: float(v.mean()) for k, v in Hw.items()},
    }

    fws = [0.00, 0.01, 0.02, 0.05, 0.10, 0.15]
    raw = {fw: [] for fw in fws}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx, initializer=_init_w, initargs=(payload,)) as ex:
        for fw, tr, res in ex.map(run_one, [(fw, tr) for fw in fws for tr in range(20)]):
            raw[fw].append(res)
    summary = {}
    for fw in fws:
        k = f"fW_{int(round(fw * 100)):02d}pct"
        s = {}
        mm = [x["mean_mass"] for x in raw[fw]]
        w1, w2 = float(np.mean([m["w_k1"] for m in mm])), float(np.mean([m["w_k2"] for m in mm]))
        s["mean_mass"] = {
            "w_k1": w1,
            "w_k2": w2,
            "gain_pct": 100.0 * (w1 - w2) / w1,
            "cov_k1": sum(m["cov_k1"] for m in mm),
            "cov_k2": sum(m["cov_k2"] for m in mm),
        }
        for fn in ("W_1D_step", "W_2D_mSD_smooth", "W_2D_smooth"):
            xs = [x[fn] for x in raw[fw]]
            s[fn] = {
                "w_B376": float(np.mean([a["w_B376"] for a in xs])),
                "cov_B376": sum(a["cov_B376"] for a in xs),
                "excl_py_B376": sum(a["excl_py_B376"] for a in xs),
                "excl_both_B376": sum(a["excl_both_B376"] for a in xs),
                "w_B2D": float(np.mean([a["w_B2D"] for a in xs])),
                "excl_py_B2D": sum(a["excl_py_B2D"] for a in xs),
                "excl_both_B2D": sum(a["excl_both_B2D"] for a in xs),
            }
        summary[k] = s
        print(
            f"[{k}] mCI: {w1:.2f}->{w2:.2f} (-{s['mean_mass']['gain_pct']:.1f}%) | "
            f"W2D_mSD B=.376(Py/Both)={s['W_2D_mSD_smooth']['excl_py_B376']}/{s['W_2D_mSD_smooth']['excl_both_B376']}, "
            f"B2D={s['W_2D_mSD_smooth']['excl_py_B2D']}/{s['W_2D_mSD_smooth']['excl_both_B2D']} | "
            f"W1D B=.376={s['W_1D_step']['excl_py_B376']}/{s['W_1D_step']['excl_both_B376']}, "
            f"B2D={s['W_1D_step']['excl_py_B2D']}/{s['W_1D_step']['excl_both_B2D']}",
            flush=True,
        )
    out_p = base / "results_real_cpp_k2/real_cpp_fw_cert_exact.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAVED exact f_W cert in {time.time() - t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
