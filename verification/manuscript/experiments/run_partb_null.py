# -*- coding: utf-8 -*-
"""20-trial R1 (Pythia 8) & R3 (Herwig 7) null-coverage verification across all 5 Step-1
observables at B = 0.376 (`real_cpp_step1_null_coverage.json`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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


def obs_fn(X: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    m, t21, msd = X[:, 0], X[:, 2], X[:, 3]
    if name == "mean_mass":
        return np.clip(m / 200.0, 0.0, 1.0), 200.0
    if name == "mean_mSD":
        return np.clip(msd / 200.0, 0.0, 1.0), 200.0
    if name == "W_1D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 80.4) / 10.0) ** 2), 1.0
    if name == "W_2D_smooth":
        return np.exp(-0.5 * ((m - 80.4) / 10.0) ** 2) * (1.0 / (1.0 + np.exp((t21 - 0.55) / 0.08))), 1.0
    if name == "W_2D_mSD_smooth":
        return np.exp(-0.5 * ((msd - 76.0) / 14.0) ** 2) * (1.0 / (1.0 + np.exp((t21 - 0.55) / 0.08))), 1.0
    raise ValueError(name)


def main() -> None:
    base = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(_REPO_ROOT)))
    d_nom = np.load(base / "prod_data" / "nom_monash_k2.npz")
    d_py8 = np.load(base / "prod_data" / "obs_closure_monash.npz")
    d_hw7 = np.load(base / "prod_data" / "obs_herwig7.npz")
    X_n, Y1_n, Y2_n = d_nom["X"].astype(np.float64), d_nom["Y1"].astype(np.float64), d_nom["Y2"].astype(np.float64)
    X_p, Y_p = d_py8["X"].astype(np.float64), d_py8["Y"].astype(np.float64)
    X_h, Y_h = d_hw7["X"].astype(np.float64), d_hw7["Y"].astype(np.float64)

    sd_y_global = np.std(Y1_n, axis=0) + 1e-12
    obs_list = ["mean_mass", "mean_mSD", "W_1D_mSD_smooth", "W_2D_smooth", "W_2D_mSD_smooth"]
    out_b = {}
    B_val = 0.376

    for oname in obs_list:
        h_n, _ = obs_fn(X_n, oname)
        h_p, _ = obs_fn(X_p, oname)
        h_h, _ = obs_fn(X_h, oname)
        th_p, th_h = float(np.mean(h_p)), float(np.mean(h_h))
        n_q = 12000
        cov_r1_k2, cov_r1_k1, cov_r3_k2, cov_r3_k1 = 0, 0, 0, 0
        for tr in range(20):
            rng = np.random.default_rng(40000 + tr)
            perm = rng.permutation(len(X_n))
            i16, i32 = perm[:16000], perm[:32000]
            n_tr_p, n_tr_s = 4000, 8000
            iq_p = rng.choice(len(X_p), size=min(n_q, len(X_p)), replace=False)
            iq_h = rng.choice(len(X_h), size=min(n_q, len(X_h)), replace=False)

            for scen_tag, Yq, th_true in [("R1", Y_p[iq_p], th_p), ("R3", Y_h[iq_h], th_h)]:
                nq_cur = len(Yq)
                n_tr_q = nq_cur // 4
                X16, h16 = X_n[i16], h_n[i16]
                Y16_1, Y16_2 = Y1_n[i16], Y2_n[i16]
                h32, Y32 = h_n[i32], Y1_n[i32]

                fam = C2FlatAdditiveSpline.create(Y16_1[:n_tr_p], sd_y=sd_y_global)
                A0_1t, A1_1t, A2_1t = fam.design_mats(Y16_1[:n_tr_p], need_derivs=True)
                A0_2t, _, _ = fam.design_mats(Y16_2[:n_tr_p], need_derivs=False)
                A0_1c, _, _ = fam.design_mats(Y16_1[n_tr_p:], need_derivs=False)
                A0_2c, _, _ = fam.design_mats(Y16_2[n_tr_p:], need_derivs=False)
                A0_qt, A1_qt, _ = fam.design_mats(Yq[:n_tr_q], need_derivs=True)
                A0_qc, A1_qc, _ = fam.design_mats(Yq[n_tr_q:], need_derivs=True)
                gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)
                br2 = fam.fit_paired_bridge(
                    h16[:n_tr_p], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
                    B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                    m_cert=16000 - n_tr_p, nQ_cert=nq_cur - n_tr_q, alpha=0.05,
                )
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
                hit2 = (c2["lo"] <= th_true <= c2["hi"])

                A0_s1t, A1_s1t, A2_s1t = fam.design_mats(Y32[:n_tr_s], need_derivs=True)
                A0_s1c, _, _ = fam.design_mats(Y32[n_tr_s:], need_derivs=False)
                gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)
                br1 = fam.fit_s1_bridge(
                    h32[:n_tr_s], A0_s1t, A0_qt, A1_qt, gram_k1,
                    B=B_val, eps1=0.0, eps2=0.0, transport_mode="auto",
                    m_cert=32000 - n_tr_s, nQ_cert=nq_cur - n_tr_q, alpha=0.05,
                )
                g1t_s, g1c_s = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
                gqt_s, gsq_ts = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
                gqc_s, gsq_cs = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
                c1 = certify_archival_s1_coupled(
                    "chi2_zeroslack", h32[n_tr_s:], g1c_s, gqc_s, gsq_cs,
                    h32[:n_tr_s], g1t_s, gqt_s, gsq_ts,
                    br1["g_range"], br1["L_g"], br1["beta_g"], B_val, 0.0, 0.0,
                    transport_mode=br1["mode"], alphas=(0.05,), h_bounds=(0.0, 1.0),
                )[0.05]
                hit1 = (c1["lo"] <= th_true <= c1["hi"])
                if scen_tag == "R1":
                    cov_r1_k2 += int(hit2)
                    cov_r1_k1 += int(hit1)
                else:
                    cov_r3_k2 += int(hit2)
                    cov_r3_k1 += int(hit1)

        out_b[oname] = {
            "B": B_val,
            "R1_cov_k2": cov_r1_k2,
            "R1_cov_k1": cov_r1_k1,
            "R3_cov_k2": cov_r3_k2,
            "R3_cov_k1": cov_r3_k1,
        }
        print(
            f"  {oname:16s} (B={B_val}): R1 cov k2={cov_r1_k2}/20, k1={cov_r1_k1}/20 | "
            f"R3(HW7) cov k2={cov_r3_k2}/20, k1={cov_r3_k1}/20",
            flush=True,
        )

    out_path = base / "results_real_cpp_k2" / "real_cpp_step1_null_coverage.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_b, indent=2), encoding="utf-8")
    print("=== PART B NULL COVERAGE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
