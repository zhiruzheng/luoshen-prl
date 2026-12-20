# -*- coding: utf-8 -*-
"""Stage C — Complete Geant4 11.2.0 (FTFP_BERT) Full-Shower & Premixed-Pileup Closure Suite.

Merges all 520 verified Stage B Geant4 shards (+ Stage A1 cut-audit & Stage A2 MinBias
convergence shards) and executes the complete PRL + Supplement statistical analysis using the
exact same certified inference engine (src/inpac_certifier_core.py) as the Delphes benchmarks:

  Part 0: Data merge, 0-NaN verification, empirical CPU wall-time ledger (Pythia 8 vs Geant4),
          Stage A1 0.5/1.0/2.0 mm cut-invariance summary, Stage A2 2k/10kA/10kB/20k MinBias
          library convergence summary.
  Part 1: Real Geant4 Pythia 8 -> Herwig 7 response shifts, empirical 6D chi^2 divergences,
          and held-out Geant4 Microscopic Witness B counterexample (GBDT/MLP AUC + truth
          composition autopsy on independent Geant4 Draw 2).
  Part 2: Exact 2x2 Orthogonal ANOVA decomposition (M_single = A + V_S + V_B + V_SB, zero
          sample-by-sample remainder) with 1,000-bootstrap 95% CIs across:
            - CaloJet-CS (pure calorimeter, zero TrackID) & PF-CHS-CS
            - mu in {0, 40, 140, 200}
            - Pythia 8 (disjoint eval N~22k) & Herwig 7 (cross-generator check)
            - m_J, m_SD, W_1D_step, W_2D_smooth, h_2D (W_2D_mSD_smooth)
          plus paired-seed symmetry & lag-1 state-reset audit.
  Part 3: Strictly disjoint Pilot (2,000 pairs) -> Blind Certification (24k Geant4 call budget:
          24k x 1 vs 12k x 2, 20 trials) out-of-sample cross-engine predictive rho-scaling,
          equal-budget k=2 vs k=1 vs split FLCI widths & coverage across R1, R2(A14), R3(HW7),
          R4(15% W), and R5(+2.5% betting-CRN JES at D_max in {1, 2} + plug-in) for all
          mu in {0, 40, 140, 200}, with explicit absorbing failure state g(fail)=0.
  Part 4: Equal-budget R4 (15% hadronic W) fixed Pythia reference exclusion flips (k=1, split FLCI,
          k=2) + R1/R3 null coverage across observables and pileup levels.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = Path(os.environ.get("LUOSHEN_G4_RUN_ROOT", str(REPO_ROOT / "data" / "geant4_fullsim")))
CUT_AUDIT_DIR = Path(os.environ.get("LUOSHEN_G4_CUT_DIR", str(RUN_ROOT / "cut_audit_shards")))
STAGE_B = RUN_ROOT / "stage_b"
MERGED_DIR = RUN_ROOT / "merged_npz"
OUT_JSON = Path(os.environ.get("LUOSHEN_G4_OUT_JSON", str(REPO_ROOT / "reruns" / "v9_guarded.json")))

for _p in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from luoshen_checks import (witness_alignment, calibrate_crn, fold_resample, require, write_json,
                            validate_cache, load_cache, audit_pools, cache_digest)
from inpac_certifier_core import (
    C2FlatAdditiveSpline,
    certify_archival_s1_coupled,
    certify_unified_k2,
    estimate_empirical_6d_divergence,
)
from run_inpac_step1_autopsy_and_obs_k2 import ak_cv, eval_obs

PT_FID = 150.0
OBS_LIST = ["mean_mass", "mean_mSD", "W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth"]


# =============================================================================
# Helper: Extract 6D jet array + fiducial pass mask from merged DataFrame
# =============================================================================
def df_extract_6d(df: pd.DataFrame, pfx: str, pt_min: float = PT_FID):
    require(df[f"{pfx}_has"].isin([0, 1]).all(), "non-binary pass flag")
    has = ((df[f"{pfx}_has"].to_numpy() == 1) & (df[f"{pfx}_pt"].to_numpy() >= pt_min))
    arr = np.column_stack([
        df[f"{pfx}_m"].to_numpy(),
        df[f"{pfx}_pt"].to_numpy(),
        df[f"{pfx}_tau21"].to_numpy(),
        df[f"{pfx}_msd"].to_numpy(),
        df[f"{pfx}_nconst"].to_numpy(),
        df[f"{pfx}_abseta"].to_numpy(),
    ]).astype(np.float32)
    return has, arr


def merge_dataset(name: str, glob_pat: str, expected_shards: int, is_pair: bool):
    npz_path = MERGED_DIR / f"{name}.npz"
    files = sorted(glob.glob(glob_pat))
    if not files and npz_path.exists():
        return load_cache(npz_path, is_pair)
    require(len(files) == expected_shards, f"{name}: incomplete shard set")
    hashes = [cache_digest(f) for f in files]
    require(len(set(hashes)) == expected_shards, f"{name}: repeated shard content")
    dfs = []
    for path in files:
        part = pd.read_csv(path, sep="\t")
        size = 100 if is_pair else 200
        require(len(part) == size and np.array_equal(part["ev_id"].to_numpy(), np.arange(size)),
                f"{path}: missing, reordered or repeated row")
        require(np.isfinite(part.to_numpy(dtype=float)).all(), f"{path}: nonfinite cells")
        part["_source_row"] = [Path(path).name+"#"+str(i) for i in part["ev_id"]]
        dfs.append(part)
    df = pd.concat(dfs, ignore_index=True)
    n_raw = len(df)
    n_nan = int(df.isna().sum().sum())
    if not (n_nan == 0):
        raise ValueError(f'{name}: found {n_nan} NaNs!')

    # Truth fiducial selection (strictly X-dependent -> preserves Y1 _|_ Y2 | X identically!)
    g_mask, X_all = df_extract_6d(df, "g", pt_min=PT_FID)
    df_f = df[g_mask].reset_index(drop=True)
    X = X_all[g_mask]
    micro = np.column_stack([
        df_f["f_ch"].to_numpy(), df_f["f_gam"].to_numpy(), df_f["f_nh"].to_numpy(),
        df_f["f_lep"].to_numpy(), df_f["f_nu"].to_numpy(),
        df_f["n_ch"].to_numpy(), df_f["n_gam"].to_numpy(), df_f["n_nh"].to_numpy(),
    ]).astype(np.float32)

    save = {"X": X, "micro": micro, "n_raw": np.int64(n_raw), "n_fid": np.int64(len(df_f))}
    save.update(row_id=df_f["_source_row"].to_numpy(dtype=str),
                ev_id=df_f["ev_id"].to_numpy(), source_sha256=np.asarray(hashes))
    if "base_seed" in df_f:
        save["base_seed"] = df_f["base_seed"].to_numpy()
    if "hepmc_event_number" in df_f:
        save["hepmc_event_number"] = df_f["hepmc_event_number"].to_numpy()
    views_0 = ["1", "j", "2"] if is_pair else ["1", "j"]
    views_pu = ["1", "j", "ind", "fpu", "fhs"] if is_pair else ["1", "j"]
    for jt in ("c", "p"):
        for v in views_0:
            h, a = df_extract_6d(df_f, f"{jt}0_{v}", pt_min=PT_FID)
            save[f"{jt}0_{v}_has"] = h
            save[f"{jt}0_{v}"] = a
        for mu in (40, 140, 200):
            for v in views_pu:
                h, a = df_extract_6d(df_f, f"{jt}{mu}_{v}", pt_min=PT_FID)
                save[f"{jt}{mu}_{v}_has"] = h
                save[f"{jt}{mu}_{v}"] = a
    validate_cache(save, is_pair, name, strict=True)
    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(npz_path)
    print(f"[MERGE] {name:16s}: shards={len(files)}/{expected_shards}, raw={n_raw}, fid={len(df_f)} ({100*len(df_f)/n_raw:.1f}%), NaN=0 -> {npz_path.name}")
    return save


# =============================================================================
# Helper: Absorbing-state design matrices for C2FlatAdditiveSpline (g(fail)=0!)
# =============================================================================
def absorbing_design_mats(fam: C2FlatAdditiveSpline, Y: np.ndarray, has: np.ndarray, need_derivs: bool):
    # Replace failed-event coordinates with safe valid median before evaluating splines,
    # then zero out entire rows where ~has -> g(fail) == 0, grad g(fail) == 0 identically!
    Y_safe = Y.copy()
    if not np.all(has):
        med = np.median(Y[has], axis=0) if np.any(has) else np.zeros(6, dtype=np.float64)
        Y_safe[~has] = med
    A0, A1, A2 = fam.design_mats(Y_safe, need_derivs)
    if not np.all(has):
        A0 = A0.copy()
        A0[~has] = 0.0
        if need_derivs and A1 is not None:
            if isinstance(A1, list):
                A1 = [a.copy() for a in A1]
                for a in A1:
                    a[~has] = 0.0
            else:
                A1 = A1.copy()
                A1[~has] = 0.0
        if need_derivs and A2 is not None:
            if isinstance(A2, list):
                A2 = [a.copy() for a in A2]
                for a in A2:
                    a[~has] = 0.0
            else:
                A2 = A2.copy()
                A2[~has] = 0.0
    return A0, A1, A2


def r5_guard(bridge, h_train, first, second, eps, p_bad, B):
    """Freeze the constant-vs-spline decision before inspecting any certificate rows."""
    h_train=np.asarray(h_train,dtype=float)
    require(0<=p_bad<=1 and eps>=0 and B>=0 and first.shape[0]==len(h_train)
            and (second is None or first.shape==second.shape),'R5 guard inputs')
    u=h_train-first@bridge["w"]
    v=h_train-second@bridge["w"] if second is not None else u
    A=max(float(np.mean((u-u.mean())*(v-v.mean()))),0.)
    lo,hi=safe_g_range(bridge["g_range"])
    fee=eps*bridge["rms_grad_tr"]+.5*bridge["beta_g"]*eps**2+(hi-lo)*p_bad
    constant=B*np.std(h_train)
    candidate=B*np.sqrt(A)+fee
    require(np.isfinite([candidate,constant]).all() and fee>=0,'R5 proxy')
    if candidate<constant:
        return bridge,eps,False
    zero=dict(bridge,w=np.zeros_like(bridge["w"]),g_range=(0.,0.),L_g=0.,
              beta_g=0.,rms_grad_tr=0.,mode="zero",lam=None)
    # The transport contribution for an identically zero function is exactly zero.
    # The empirical radius is unchanged and remains in the calibration record.
    return zero,0.,True


def safe_g_range(br_g_range):
    # Ensure 0.0 (absorbing-state value g(fail)=0) lies strictly inside [g_lo, g_hi]
    return (min(float(br_g_range[0]), 0.0), max(float(br_g_range[1]), 0.0))


# =============================================================================
# Part 0: Empirical CPU Ledger + Stage A1 Cut Audit + Stage A2 MinBias Conv
# =============================================================================
def audit_cpu_and_p0():
    py_times, g4_per_call, g4_tot_calls = [], [], 0
    for fn in sorted(glob.glob(str(STAGE_B / "logs" / "b1_*.out"))):
        txt = open(fn, errors="replace").read()
        m1 = re.search(r"PYTHIA8_100_SEC=([0-9.]+)", txt)
        m2 = re.search(r"g4_calls=(\d+)\s+g4_sec=([0-9.]+)\s+sec_per_g4_call=([0-9.]+)", txt)
        if m1:
            py_times.append(float(m1.group(1)) / 100.0)
        if m2:
            g4_tot_calls += int(m2.group(1))
            g4_per_call.append(float(m2.group(3)))

    require(g4_per_call and py_times and min(g4_per_call) > 0 and min(py_times) > 0,
            "missing measured timing logs; no fallback constants")
    cpu = {
        "n_b1_logs": len(g4_per_call),
        "total_b1_g4_calls": int(g4_tot_calls),
        "pythia8_ms_per_ev_mean": float(np.mean(py_times) * 1000.0),
        "pythia8_ms_per_ev_sd": float(np.std(py_times) * 1000.0),
        "geant4_s_per_call_mean": float(np.mean(g4_per_call)),
        "geant4_s_per_call_sd": float(np.std(g4_per_call)),
    }
    cpu["ratio_g4_over_py8"] = cpu["geant4_s_per_call_mean"] / (cpu["pythia8_ms_per_ev_mean"] / 1000.0)
    cpu["generator_share_pct"] = 100.0 / (1.0 + cpu["ratio_g4_over_py8"])

    # Stage A1 cut invariance summary (0.5 / 1.0 / 2.0 mm on 100 identical paired events)
    cut_audit = {}
    for cut in ("0.5", "1.0", "2.0"):
        dfs = [pd.read_csv(str(CUT_AUDIT_DIR / f"cut_{cut}_s{s}.tsv"), sep="\t") for s in range(5)]
        df = pd.concat(dfs, ignore_index=True)
        m = (df["g_has"] == 1) & (df["g_pt"] >= PT_FID) & (df["c0_1_has"] == 1) & (df["c0_2_has"] == 1) & (df["p0_1_has"] == 1) & (df["p0_2_has"] == 1)
        d = df[m]
        ent = {"n_kept": int(len(d))}
        for jn, p1, p2 in (("calo", "c0_1", "c0_2"), ("pf", "p0_1", "p0_2")):
            dm = d[f"{p1}_m"] - d["g_m"]
            ent[jn] = {
                "pt_ratio_mean": float((d[f"{p1}_pt"] / d["g_pt"]).mean()),
                "pt_ratio_sd": float((d[f"{p1}_pt"] / d["g_pt"]).std()),
                "m_rec_mean": float(d[f"{p1}_m"].mean()),
                "dm_sd": float(dm.std()),
                "dm_p90": float(np.percentile(np.abs(dm), 90)),
                "jitter_m": float((d[f"{p1}_m"] - d[f"{p2}_m"]).std() / np.sqrt(2.0)),
                "jitter_msd": float((d[f"{p1}_msd"] - d[f"{p2}_msd"]).std() / np.sqrt(2.0)),
            }
        cut_audit[cut] = ent

    # Stage A2 MinBias library convergence summary (2k / 10kA / 10kB / 20k)
    mblib_conv = {}
    for lname in ("lib2k", "lib10kA", "lib10kB", "lib20k"):
        cdfs = [pd.read_csv(f"{RUN_ROOT}/mblib_conv_shards/conv_{lname}_s{s}.tsv", sep="\t") for s in range(8)]
        cdf = pd.concat(cdfs, ignore_index=True)
        cd = cdf[(cdf["g_has"] == 1) & (cdf["g_pt"] >= PT_FID)].reset_index(drop=True)
        ent = {"n_fid": int(len(cd))}
        for mu in (40, 140, 200):
            for jn, jc in (("calo", "c"), ("pf", "p")):
                h1, Y1 = df_extract_6d(cd, f"{jc}{mu}_1")
                h22, Y22 = df_extract_6d(cd, f"{jc}{mu}_ind")
                h21, Y21 = df_extract_6d(cd, f"{jc}{mu}_fpu")
                h12, Y12 = df_extract_6d(cd, f"{jc}{mu}_fhs")
                m_g = cd["g_m"].to_numpy()
                dm = Y1[h1, 0] - m_g[h1]
                # Raw mass residual ANOVA on the library slice
                R11 = m_g - np.where(h1, Y1[:, 0], 0.0)
                R22 = m_g - np.where(h22, Y22[:, 0], 0.0)
                R21 = m_g - np.where(h21, Y21[:, 0], 0.0)
                R12 = m_g - np.where(h12, Y12[:, 0], 0.0)
                M = float(0.25 * np.mean(R11**2 + R12**2 + R21**2 + R22**2))
                A = float(0.5 * np.mean(R11 * R22 + R12 * R21))
                VSB = float(0.25 * np.mean((R11 - R12 - R21 + R22)**2))
                ent[f"{jn}_mu{mu}"] = {
                    "m_rec_mean": float(Y1[h1, 0].mean()),
                    "dm_sd": float(dm.std()),
                    "dm_p90": float(np.percentile(np.abs(dm), 90)),
                    "A_pct": float(100.0 * A / max(M, 1e-12)),
                    "VSB_pct": float(100.0 * VSB / max(M, 1e-12)),
                }
        mblib_conv[lname] = ent

    return {"cpu_ledger": cpu, "cut_invariance": cut_audit, "minbias_convergence": mblib_conv}


# =============================================================================
# Part 1: Geant4 Py8->HW7 Mismatch, 6D Divergences, & Held-Out Witness B
# =============================================================================
def run_part1_mismatch_and_witness(nom, hw7, a14, r1, zw):
    out = {}
    X_nom, X_hw, X_a14, X_r1, X_zw = nom["X"], hw7["X"], a14["X"], r1["X"], zw["X"]

    # Empirical 6D chi^2 divergences on real Geant4 truth jets
    rng = np.random.default_rng(20260901)
    n_r4 = 6000
    n_w = int(0.15 * n_r4)
    X_r4 = np.vstack([X_r1[: n_r4 - n_w], X_zw[:n_w]])
    out["div_6d"] = {
        "py8_to_hw7": estimate_empirical_6d_divergence(X_nom[:12000], X_hw[:8000], seed=1),
        "py8_to_a14": estimate_empirical_6d_divergence(X_nom[:12000], X_a14[:4000], seed=2),
        "py8_to_r4_15w": estimate_empirical_6d_divergence(X_nom[:12000], X_r4, seed=3),
    }

    # Direct Pythia 8 -> Herwig 7 mean jet mass shifts (truth vs Geant4 reco)
    dm_truth = float(X_hw[:, 0].mean() - X_nom[:, 0].mean())
    shifts = {"truth_m_py8": float(X_nom[:, 0].mean()), "truth_m_hw7": float(X_hw[:, 0].mean()), "delta_truth": dm_truth}
    for jn, jc in (("calo", "c"), ("pf", "p")):
        for mu in (0, 40, 140, 200):
            mn = nom[f"{jc}{mu}_1"][nom[f"{jc}{mu}_1_has"], 0].mean()
            mh = hw7[f"{jc}{mu}_1"][hw7[f"{jc}{mu}_1_has"], 0].mean()
            shifts[f"{jn}_mu{mu}"] = {
                "m_py8": float(mn), "m_hw7": float(mh), "delta_reco": float(mh - mn),
                "opposite_sign": bool((mh - mn) * dm_truth < 0),
            }
    out["py8_to_hw7_shifts"] = shifts

    # Held-out Geant4 Microscopic Witness B counterexample (mu=0, PF-CHS & CaloJet)
    # Split nom into Fit (first 12,000 fid pairs) and Held-out Audit (next 12,000 fid pairs)!
    # Use independent Geant4 Draw 2 (Y2) on held-out fold for AUC & distribution audit!
    require(len(X_nom)>=24000 and len(X_hw)>=6000 and len(X_zw)>=900 and len(X_r1)>=5100,
            "insufficient independent rows for witness controls")
    n_half = 12000
    witness_out = {}
    for jn, jc in (("pf", "p"), ("calo", "c")):
        Y1_fit = nom[f"{jc}0_1"][:n_half].astype(np.float64)
        H1_fit = nom[f"{jc}0_1_has"][:n_half]
        X_fit = X_nom[:n_half].astype(np.float64)

        X_aud = X_nom[n_half : 2 * n_half].astype(np.float64)
        M_aud = nom["micro"][n_half : 2 * n_half].astype(np.float64)
        Y1_aud = nom[f"{jc}0_1"][n_half : 2 * n_half].astype(np.float64)
        H1_aud = nom[f"{jc}0_1_has"][n_half : 2 * n_half]
        Y2_aud = nom[f"{jc}0_2"][n_half : 2 * n_half].astype(np.float64)
        H2_aud = nom[f"{jc}0_2_has"][n_half : 2 * n_half]

        # Kernel training, scale and tilt calibration use only the fit fold.
        # Self-normalized radii in the audit fold are empirical diagnostics.
        Y2_fit = nom[f"{jc}0_2"][:n_half].astype(np.float64)
        H2_fit = nom[f"{jc}0_2_has"][:n_half]

        mu_y6 = Y1_fit[H1_fit].mean(axis=0)
        sd_y6 = np.maximum(Y1_fit[H1_fit].std(axis=0), 1e-6)

        def feat7(Y, H):
            Z = np.zeros((len(Y), 7), dtype=np.float64)
            Z[H, :6] = (Y[H] - mu_y6) / sd_y6
            Z[:, 6] = H.astype(np.float64)
            return Z

        Z1_fit, Z2_fit = feat7(Y1_fit, H1_fit), feat7(Y2_fit, H2_fit)
        Z1_aud, Z2_aud = feat7(Y1_aud, H1_aud), feat7(Y2_aud, H2_aud)

        # Multi-scale RBF kernel features (180 centers x 2 bandwidths + linear + intercept = 368 features)
        rng_k = np.random.default_rng(2026)
        c_idx = rng_k.choice(len(Z1_fit), size=180, replace=False)
        centers = Z1_fit[c_idx]
        def rbf_design(Z):
            d2 = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            return np.hstack([
                np.ones((len(Z), 1)),
                Z,
                np.exp(-d2 / (2.0 * 3.0 ** 2)),
                np.exp(-d2 / (2.0 * 1.5 ** 2)),
            ])

        nf = int(0.75 * len(Z1_fit))
        P1_tr, P2_tr = rbf_design(Z1_fit[:nf]), rbf_design(Z2_fit[:nf])
        P1_va, P2_va = rbf_design(Z1_fit[nf:]), rbf_design(Z2_fit[nf:])
        m_tr, m_va = X_fit[:nf, 0], X_fit[nf:, 0]

        G_raw = 0.5 * (P1_tr.T @ P2_tr + P2_tr.T @ P1_tr) / nf
        ev, U = np.linalg.eigh(G_raw)
        G_psd = (U * np.maximum(ev, 0.0)) @ U.T
        rhs_k = 0.5 * (P2_tr.T @ m_tr + P1_tr.T @ m_tr) / nf

        best_val, best_w = np.inf, None
        for lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
            w_cand = np.linalg.solve(G_psd + lam * np.eye(G_psd.shape[0]), rhs_k)
            r1_v = m_va - P1_va @ w_cand
            r2_v = m_va - P2_va @ w_cand
            val_loss = float(np.mean(r1_v * r2_v))
            if val_loss < best_val:
                best_val, best_w = val_loss, w_cand

        r1_aud = X_aud[:, 0] - rbf_design(Z1_aud) @ best_w
        r2_aud = X_aud[:, 0] - rbf_design(Z2_aud) @ best_w
        r_cal = m_va - P1_va @ best_w
        mu_r, sd_r = float(r_cal.mean()), max(float(r_cal.std()), 1e-6)
        z_cal = np.clip((r_cal - mu_r) / sd_r, -3.5, 3.5)
        z1_aud = np.clip((r1_aud - mu_r) / sd_r, -3.5, 3.5)
        z2_aud = np.clip((r2_aud - mu_r) / sd_r, -3.5, 3.5)

        res_by_B = {}
        for B_val in (0.376, 0.465):
            # Freeze the slope on validation rows. Audit radii can exceed target B.
            def solve_tilt(sign):
                lo_c, hi_c = 0.0, 2.0
                for _ in range(45):
                    mid = 0.5 * (lo_c + hi_c)
                    w1 = np.maximum(0.0, 1.0 + sign * mid * z_cal); w1 /= w1.mean()
                    b_dir = float(np.sqrt(np.mean((w1 - 1.0) ** 2)))
                    if b_dir <= B_val:
                        lo_c = mid
                    else:
                        hi_c = mid
                w1 = np.maximum(0.0, 1.0 + sign * lo_c * z1_aud); w1 /= w1.mean()
                w2 = np.maximum(0.0, 1.0 + sign * lo_c * z2_aud); w2 /= w2.mean()
                b_dir = float(np.sqrt(np.mean((w1 - 1.0) ** 2)))
                b_unb = float(np.sqrt(max(0.0, np.mean((w1 - 1.0) * (w2 - 1.0)))))
                return w1, w2, b_dir, b_unb

            wp, wp2, b_p, b_p_unb = solve_tilt(+1.0)
            wm, wm2, b_m, b_m_unb = solve_tilt(-1.0)
            mu_p = float(np.mean(wp * X_aud[:, 0]))
            mu_m = float(np.mean(wm * X_aud[:, 0]))
            delta_true = mu_p - mu_m

            # AUC train/test assignment precedes weighted draws from event rows.
            rng_w = np.random.default_rng(7700 + int(B_val * 1000))
            (pt, mt), (pv, mv) = fold_resample(wp, wm, rng_w)
            Z_tr, Z_te = Z2_aud[np.r_[pt, mt]], Z2_aud[np.r_[pv, mv]]
            y_tr = np.r_[np.ones(len(pt)), np.zeros(len(mt))]
            y_te = np.r_[np.ones(len(pv)), np.zeros(len(mv))]
            gbdt = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=11).fit(Z_tr, y_tr)
            auc_gbdt = float(roc_auc_score(y_te, gbdt.predict_proba(Z_te)[:, 1]))

            sc_s = StandardScaler().fit(Z_tr)
            mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=False, random_state=12).fit(sc_s.transform(Z_tr), y_tr)
            auc_mlp = float(roc_auc_score(y_te, mlp.predict_proba(sc_s.transform(Z_te))[:, 1]))

            # Independent Geant4 Draw 2 mean reco mass shift
            m2_p = float(np.mean(wp[H2_aud] * Y2_aud[H2_aud, 0]) / np.mean(wp[H2_aud]))
            m2_m = float(np.mean(wm[H2_aud] * Y2_aud[H2_aud, 0]) / np.mean(wm[H2_aud]))

            # Truth microscopic composition shifts (P_+ vs P_- in sigma units)
            micro_names = ["f_ch", "f_gam", "f_nh", "f_lep", "f_nu", "n_ch", "n_gam", "n_nh"]
            m_shifts = {}
            for k, mn in enumerate(micro_names):
                col = M_aud[:, k]
                sd_k = max(float(col.std()), 1e-8)
                m_shifts[mn] = float((np.mean(wp * col) - np.mean(wm * col)) / sd_k)

            res_by_B[f"B_{B_val:.3f}"] = {
                "B_plus_direct": b_p, "B_minus_direct": b_m,
                "B_plus_crossplug": b_p_unb, "B_minus_crossplug": b_m_unb,
                "point_radius_within_target": max(b_p, b_m) <= B_val,
                "auc_row_overlap": 0, "tilt_fit_only": True,
                "mu_true_plus": mu_p, "mu_true_minus": mu_m,
                "delta_true_gev": float(delta_true),
                "fixed_bridge_draw2": witness_alignment(
                    X_aud[:,0], X_aud[:,0]-r1_aud, X_aud[:,0]-r2_aud, wp,wm,wp2,wm2),
                "delta_reco_draw2_gev": float(m2_p - m2_m),
                "auc_gbdt_draw2": auc_gbdt,
                "auc_mlp_draw2": auc_mlp,
                "mlp_steps": int(mlp.n_iter_), "mlp_at_iteration_limit": bool(mlp.n_iter_ >= mlp.max_iter),
                "micro_shifts_sigma": m_shifts,
            }

        # Positive controls: Pythia 8 vs Herwig 7 AND Pythia 8 vs R4 (15% W) on 6D Geant4 Draw 1
        Z_pos_tr = np.vstack([
            feat7(nom[f"{jc}0_1"][:3000], nom[f"{jc}0_1_has"][:3000]),
            feat7(hw7[f"{jc}0_1"][:3000], hw7[f"{jc}0_1_has"][:3000]),
        ])
        y_pos_tr = np.concatenate([np.zeros(3000), np.ones(3000)])
        Z_pos_te = np.vstack([
            feat7(nom[f"{jc}0_1"][3000:6000], nom[f"{jc}0_1_has"][3000:6000]),
            feat7(hw7[f"{jc}0_1"][3000:6000], hw7[f"{jc}0_1_has"][3000:6000]),
        ])
        y_pos_te = np.concatenate([np.zeros(3000), np.ones(3000)])
        auc_pos_hw = float(roc_auc_score(
            y_pos_te,
            HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=13).fit(Z_pos_tr, y_pos_tr).predict_proba(Z_pos_te)[:, 1]
        ))
        # R4 15% W positive control
        Z_r4_all = np.vstack([
            feat7(r1[f"{jc}0_1"][:5100], r1[f"{jc}0_1_has"][:5100]),
            feat7(zw[f"{jc}0_1"][:900], zw[f"{jc}0_1_has"][:900]),
        ])
        rng_p = np.random.default_rng(99)
        Z_r4_all = Z_r4_all[rng_p.permutation(6000)]
        Z_w_tr = np.vstack([feat7(nom[f"{jc}0_1"][:3000], nom[f"{jc}0_1_has"][:3000]), Z_r4_all[:3000]])
        Z_w_te = np.vstack([feat7(nom[f"{jc}0_1"][3000:6000], nom[f"{jc}0_1_has"][3000:6000]), Z_r4_all[3000:]])
        auc_pos_r4 = float(roc_auc_score(
            y_pos_te,
            HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=14).fit(Z_w_tr, y_pos_tr).predict_proba(Z_w_te)[:, 1]
        ))
        res_by_B["pos_ctrl_hw7_auc"] = auc_pos_hw
        res_by_B["pos_ctrl_r4_15w_auc"] = auc_pos_r4
        witness_out[jn] = res_by_B

    out["witness_b_geant4"] = witness_out
    return out


# =============================================================================
# Part 2: Exact 2x2 Orthogonal ANOVA Decomposition (A + V_S + V_B + V_SB)
#         & Disjoint Pilot rho_pilot Estimation + State-Reset Audit
# =============================================================================
def anova_4way_exact(R11, R12, R21, R22, n_boot=1000, seed=42):
    require(n_boot > 0 and np.ndim(R11)==1 and len(R11)>1 and all(
        np.shape(x)==np.shape(R11) and np.isfinite(x).all() for x in (R11,R12,R21,R22)),
        "invalid or unaligned four-way residuals")
    M_ev = 0.25 * (R11**2 + R12**2 + R21**2 + R22**2)
    A_ev = 0.5 * (R11 * R22 + R12 * R21)
    VSB_ev = 0.25 * (R11 - R12 - R21 + R22) ** 2
    QS_ev = 0.25 * ((R11 - R21) ** 2 + (R12 - R22) ** 2)
    QB_ev = 0.25 * ((R11 - R12) ** 2 + (R21 - R22) ** 2)
    VS_ev = QS_ev - VSB_ev
    VB_ev = QB_ev - VSB_ev
    if not (float(np.max(np.abs(A_ev + VS_ev + VB_ev + VSB_ev - M_ev))) < 1e-08):
        raise ValueError('invariant violated: float(np.max(np.abs(A_ev + VS_ev + VB_ev + VSB_ev - M_ev))) < 1e-08')

    M = float(M_ev.mean())
    A = float(A_ev.mean())
    VS = float(VS_ev.mean())
    VB = float(VB_ev.mean())
    VSB = float(VSB_ev.mean())
    Vtot = VS + VB + VSB
    require(A > 1e-12 and M > 0, "rho undefined for nonpositive cross moment")
    rho = Vtot / A

    rng = np.random.default_rng(seed)
    n = len(R11)
    rhos, a_f, vs_f, vb_f, vsb_f = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m_b = max(float(M_ev[idx].mean()), 1e-12)
        a_b = float(A_ev[idx].mean())
        vs_b = float(VS_ev[idx].mean())
        vb_b = float(VB_ev[idx].mean())
        vsb_b = float(VSB_ev[idx].mean())
        if a_b > 1e-12:
            rhos.append((vs_b + vb_b + vsb_b) / a_b)
        a_f.append(100.0 * a_b / m_b)
        vs_f.append(100.0 * vs_b / m_b)
        vb_f.append(100.0 * vb_b / m_b)
        vsb_f.append(100.0 * vsb_b / m_b)
    return {
        "n_eval": int(n),
        "M": M, "A": A, "VS": VS, "VB": VB, "VSB": VSB, "Vtot": Vtot,
        "sd_sys": float(np.sqrt(max(A, 0.0))),
        "sd_tot": float(np.sqrt(max(M, 0.0))),
        "A_pct": float(100.0 * A / max(M, 1e-12)),
        "VS_pct": float(100.0 * VS / max(M, 1e-12)),
        "VB_pct": float(100.0 * VB / max(M, 1e-12)),
        "VSB_pct": float(100.0 * VSB / max(M, 1e-12)),
        "A_ci": [float(x) for x in np.percentile(a_f, [2.5, 97.5])],
        "VS_ci": [float(x) for x in np.percentile(vs_f, [2.5, 97.5])],
        "VB_ci": [float(x) for x in np.percentile(vb_f, [2.5, 97.5])],
        "VSB_ci": [float(x) for x in np.percentile(vsb_f, [2.5, 97.5])],
        "rho": float(rho), "n_invalid_bootstrap_A": n_boot - len(rhos),
        "rho_ci": [float(x) for x in np.percentile(rhos, [2.5, 97.5])] if rhos else [0.0, 0.0],
        "dw_asymp_pct": float(100.0 * (1.0 - 1.0 / np.sqrt(1.0 + max(rho, 0.0)))),
    }


def run_part2_anova_and_pilot(nom, hw7, n_pilot=2000):
    # Strictly disjoint Pilot fold: nom[:n_pilot] (2,000 paired events -> NEVER used in Part 3 blind CIs!)
    # Full ANOVA on nom: fit bridge on first 4,000 of blind pool, evaluate on remaining ~20,000!
    # Also compute exact pilot rho_pilot purely inside the disjoint 2,000-pair pilot fold (600 train / 1,400 eval)!
    out = {"full_anova_py8": {}, "pilot_rho_py8": {}, "full_anova_hw7": {}, "independence_audit": {}}

    for gen_tag, ds, n_tr, eval_start, target_key in (
        ("py8_full", nom, 4000, 6000, "full_anova_py8"),
        ("py8_pilot", nom, 600, 600, "pilot_rho_py8"),
        ("hw7_full", hw7, 2000, 2000, "full_anova_hw7"),
    ):
        if gen_tag == "py8_pilot":
            X_tr = ds["X"][:n_tr].astype(np.float64)
            X_ev = ds["X"][n_tr:n_pilot].astype(np.float64)
            sl_tr = slice(0, n_tr)
            sl_ev = slice(n_tr, n_pilot)
        elif gen_tag == "py8_full":
            X_tr = ds["X"][n_pilot : n_pilot + n_tr].astype(np.float64)
            X_ev = ds["X"][n_pilot + n_tr :].astype(np.float64)
            sl_tr = slice(n_pilot, n_pilot + n_tr)
            sl_ev = slice(n_pilot + n_tr, None)
        else:
            X_tr = ds["X"][:n_tr].astype(np.float64)
            X_ev = ds["X"][n_tr:].astype(np.float64)
            sl_tr = slice(0, n_tr)
            sl_ev = slice(n_tr, None)

        for jn, jc in (("calo", "c"), ("pf", "p")):
            for mu in (0, 40, 140, 200):
                Y1_tr, H1_tr = ds[f"{jc}{mu}_1"][sl_tr].astype(np.float64), ds[f"{jc}{mu}_1_has"][sl_tr]
                Y2_tr = ds[f"{jc}{mu}_{'2' if mu == 0 else 'ind'}"][sl_tr].astype(np.float64)
                H2_tr = ds[f"{jc}{mu}_{'2' if mu == 0 else 'ind'}_has"][sl_tr]
                sd_y = np.maximum(np.std(Y1_tr[H1_tr], axis=0), 1e-3)
                fam = C2FlatAdditiveSpline.create(Y1_tr[H1_tr], sd_y=sd_y)
                A0_1t, A1_1t, A2_1t = absorbing_design_mats(fam, Y1_tr, H1_tr, True)
                A0_2t, _, _ = absorbing_design_mats(fam, Y2_tr, H2_tr, False)
                gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

                Y11_ev, H11_ev = ds[f"{jc}{mu}_1"][sl_ev].astype(np.float64), ds[f"{jc}{mu}_1_has"][sl_ev]
                A0_11, _, _ = absorbing_design_mats(fam, Y11_ev, H11_ev, False)
                if mu == 0:
                    Y22_ev, H22_ev = ds[f"{jc}0_2"][sl_ev].astype(np.float64), ds[f"{jc}0_2_has"][sl_ev]
                    A0_22, _, _ = absorbing_design_mats(fam, Y22_ev, H22_ev, False)
                else:
                    Y22_ev, H22_ev = ds[f"{jc}{mu}_ind"][sl_ev].astype(np.float64), ds[f"{jc}{mu}_ind_has"][sl_ev]
                    Y21_ev, H21_ev = ds[f"{jc}{mu}_fpu"][sl_ev].astype(np.float64), ds[f"{jc}{mu}_fpu_has"][sl_ev]
                    Y12_ev, H12_ev = ds[f"{jc}{mu}_fhs"][sl_ev].astype(np.float64), ds[f"{jc}{mu}_fhs_has"][sl_ev]
                    A0_22, _, _ = absorbing_design_mats(fam, Y22_ev, H22_ev, False)
                    A0_21, _, _ = absorbing_design_mats(fam, Y21_ev, H21_ev, False)
                    A0_12, _, _ = absorbing_design_mats(fam, Y12_ev, H12_ev, False)

                for oname in OBS_LIST:
                    h_tr, sc, _ = eval_obs(X_tr, oname)
                    h_ev, _, _ = eval_obs(X_ev, oname)
                    br = fam.fit_paired_bridge(
                        h_tr, A0_1t, A0_2t, A0_1t, A1_1t, gram_k2,
                        B=0.376, eps1=0.0, eps2=0.0, transport_mode="zero",
                        m_cert=10000, nQ_cert=4500, alpha=0.05,
                    )
                    w = br["w"]
                    R11 = (h_ev - A0_11 @ w) * sc
                    R22 = (h_ev - A0_22 @ w) * sc
                    if mu == 0:
                        res = anova_4way_exact(R11, R11, R22, R22, n_boot=1000, seed=101)
                    else:
                        R21 = (h_ev - A0_21 @ w) * sc
                        R12 = (h_ev - A0_12 @ w) * sc
                        res = anova_4way_exact(R11, R12, R21, R22, n_boot=1000, seed=101)
                    out[target_key][f"{jn}_mu{mu}_{oname}"] = res

                    # Record large-N paired-seed symmetry & lag-1 state-reset audit on py8_full mu=0 mean_mass
                    if gen_tag == "py8_full" and mu == 0 and oname == "mean_mass":
                        diff = R11 - R22
                        z_sym = float(diff.mean() / (diff.std() / np.sqrt(len(diff))))
                        lag1 = float(np.corrcoef(diff[:-1], diff[1:])[0, 1])
                        out["independence_audit"][jn] = {
                            "n_eval": int(len(diff)),
                            "mean_diff_gev": float(diff.mean()),
                            "z_symmetry": z_sym,
                            "jitter_sd_gev": float(diff.std() / np.sqrt(2.0)),
                            "lag1_autocorr": lag1,
                            "se_1_over_sqrtN": float(1.0 / np.sqrt(len(diff))),
                        }
    return out


# =============================================================================
# Part 3 & 4: Blind Equal-Budget Certification (24k G4 calls: 24kx1 vs 12kx2,
#             20 trials) + Split FLCI + CRN JES R5 + R4 15% W Exclusion Flips
# =============================================================================
_G: dict = {}


def _init_worker(payload: dict):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(payload)


def _run_blind_trial(args):
    tr, jn, jc, mu = args
    nom = _G["nom"]
    r1, r2, r3, zw = _G["r1"], _G["r2"], _G["r3"], _G["zw"]
    n_pilot = _G["n_pilot"]

    # Strictly disjoint blind pool (nom[n_pilot:])!
    X_pool = nom["X"][n_pilot:].astype(np.float64)
    Y1_pool = nom[f"{jc}{mu}_1"][n_pilot:].astype(np.float64)
    H1_pool = nom[f"{jc}{mu}_1_has"][n_pilot:]
    Y2_pool = nom[f"{jc}{mu}_{'2' if mu == 0 else 'ind'}"][n_pilot:].astype(np.float64)
    H2_pool = nom[f"{jc}{mu}_{'2' if mu == 0 else 'ind'}_has"][n_pilot:]
    Yj_pool = nom[f"{jc}{mu}_j"][n_pilot:].astype(np.float64)
    Hj_pool = nom[f"{jc}{mu}_j_has"][n_pilot:]

    require(len(X_pool) >= 24000, "insufficient blind rows")
    N_call = 24000  # Exact equal Geant4 call budget: N_call x 1 vs (N_call/2) x 2!
    m_k2 = N_call // 2
    n_tr2, n_tr1 = m_k2 // 4, N_call // 4  # 25% train / 75% cert

    rng = np.random.default_rng(120000 + 173 * tr + (0 if jn == "pf" else 50000) + mu * 19)
    perm = rng.permutation(len(X_pool))
    idx24 = perm[:N_call]
    idx12 = idx24[:m_k2]

    X24, Y24, H24 = X_pool[idx24], Y1_pool[idx24], H1_pool[idx24]
    X12, Y12_1, H12_1 = X_pool[idx12], Y1_pool[idx12], H1_pool[idx12]
    Y12_2, H12_2 = Y2_pool[idx12], H2_pool[idx12]

    # Separate CRN calibration slice from the training fold (first 2,000 of idx12)
    Y1_crn, H1_crn = Y12_1[:2000], H12_1[:2000]
    Yj_crn, Hj_crn = Yj_pool[idx12[:2000]], Hj_pool[idx12[:2000]]

    # Observed target datasets (n_Q = 6,000 for R1/R3/R4/R5, 4,000 for R2 A14)
    def sample_obs(ds, key, n_q, rng_loc):
        idx = rng_loc.choice(len(ds["X"]), size=n_q, replace=False)
        return ds["X"][idx].astype(np.float64), ds[f"{jc}{mu}_{key}"][idx].astype(np.float64), ds[f"{jc}{mu}_{key}_has"][idx]

    Xr1, Yr1, Hr1 = sample_obs(r1, "1", 6000, rng)
    Xr3, Yr3, Hr3 = sample_obs(r3, "1", 6000, rng)
    Xr2, Yr2, Hr2 = sample_obs(r2, "1", min(4000, len(r2["X"])), rng)
    # R5: +2.5% JES on R3 (Herwig 7) & R1 (Pythia 8)
    Xr5, Yr5, Hr5 = sample_obs(r3, "j", 6000, rng)
    Xr5_r1, Yr5_r1, Hr5_r1 = sample_obs(r1, "j", 6000, rng)

    # R4: 15% hadronic W injection (5,100 R1 + 900 Z+W = 6,000)
    iq4 = rng.choice(len(r1["X"]), size=5100, replace=False)
    iw4 = rng.choice(len(zw["X"]), size=900, replace=False)
    p4 = rng.permutation(6000)
    Xr4 = np.vstack([r1["X"][iq4], zw["X"][iw4]])[p4].astype(np.float64)
    Yr4 = np.vstack([r1[f"{jc}{mu}_1"][iq4], zw[f"{jc}{mu}_1"][iw4]])[p4].astype(np.float64)
    Hr4 = np.concatenate([r1[f"{jc}{mu}_1_has"][iq4], zw[f"{jc}{mu}_1_has"][iw4]])[p4]

    sd_y = np.maximum(np.std(Y12_1[:n_tr2][H12_1[:n_tr2]], axis=0), 1e-3)
    fam = C2FlatAdditiveSpline.create(Y12_1[:n_tr2][H12_1[:n_tr2]], sd_y=sd_y)

    A0_1t, A1_1t, A2_1t = absorbing_design_mats(fam, Y12_1[:n_tr2], H12_1[:n_tr2], True)
    A0_2t, _, _ = absorbing_design_mats(fam, Y12_2[:n_tr2], H12_2[:n_tr2], False)
    A0_1c, _, _ = absorbing_design_mats(fam, Y12_1[n_tr2:], H12_1[n_tr2:], False)
    A0_2c, _, _ = absorbing_design_mats(fam, Y12_2[n_tr2:], H12_2[n_tr2:], False)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = absorbing_design_mats(fam, Y24[:n_tr1], H24[:n_tr1], True)
    A0_s1c, _, _ = absorbing_design_mats(fam, Y24[n_tr1:], H24[n_tr1:], False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)

    B_val = 0.376  # Exact reference B matched to Delphes benchmark!
    # Scale for the R5 metric cannot use CRN calibration events.
    sd_crn = np.maximum(np.std(Y12_1[2000:n_tr2][H12_1[2000:n_tr2]], axis=0), 1e-3)
    cal1, cal2 = [calibrate_crn(Y1_crn, H1_crn, Yj_crn, Hj_crn, sd_crn, B_val, cap)
                  for cap in (1., 2.)]
    eps2_plug, eps2_bet1, eps2_bet2 = cal1["eps2_plugin"], cal1["eps2"], cal2["eps2"]
    flip_rate = cal1["flip_rate"]

    def run_scenario(Yq, Hq, oname, B_use, eps2_use, tmode, alphas_use=(0.05,), jump=0.):
        alpha_main = alphas_use[0]
        n_q = len(Yq)
        n_trq = n_q // 4
        n_ceq = n_q - n_trq
        A0_qt, A1_qt, _ = absorbing_design_mats(fam, Yq[:n_trq], Hq[:n_trq], True)
        A0_qc, A1_qc, _ = absorbing_design_mats(fam, Yq[n_trq:], Hq[n_trq:], True)

        h12, sc, _ = eval_obs(X12, oname)
        h24, _, _ = eval_obs(X24, oname)

        br2 = fam.fit_paired_bridge(
            h12[:n_tr2], A0_1t, A0_2t, A0_qt, A1_qt, gram_k2,
            B=B_use, eps1=0.0, eps2=eps2_use, transport_mode=tmode,
            m_cert=m_k2 - n_tr2, nQ_cert=n_ceq, alpha=alpha_main,
        )
        eps_pair, zero_pair = eps2_use, False
        if tmode=="w2" and alpha_main==.04:
            br2,eps_pair,zero_pair=r5_guard(br2,h12[:n_tr2],A0_1t,A0_2t,eps2_use,jump,B_use)
        g1t, g2t = A0_1t @ br2["w"], A0_2t @ br2["w"]
        g1c, g2c = A0_1c @ br2["w"], A0_2c @ br2["w"]
        gqt, gsq_t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br2["w"])
        gqc, gsq_c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br2["w"])
        gr2 = safe_g_range(br2["g_range"])
        L2 = br2["L_g"] if eps2_use > 0 else 0.0
        b2 = br2["beta_g"] if eps2_use > 0 else 0.0
        # Pay a full oscillation on the entire transferred exceptional set.
        flip_pad = (gr2[1] - gr2[0]) * jump

        c2 = certify_unified_k2(
            "chi2_zeroslack", X12[n_tr2:], h12[n_tr2:], g1c, g2c, gqc, gsq_c,
            X12[:n_tr2], h12[:n_tr2], g1t, g2t, gqt, gsq_t,
            gr2, L2, b2, B_use, 0.0, eps_pair,
            transport_mode=br2["mode"], alphas=alphas_use, h_bounds=(0.0, 1.0),
        )

        br1 = fam.fit_s1_bridge(
            h24[:n_tr1], A0_s1t, A0_qt, A1_qt, gram_k1,
            B=B_use, eps1=0.0, eps2=eps2_use, transport_mode=tmode,
            m_cert=N_call - n_tr1, nQ_cert=n_ceq, alpha=alpha_main,
        )
        eps_single, zero_single = eps2_use, False
        if tmode=="w2" and alpha_main==.04:
            br1,eps_single,zero_single=r5_guard(br1,h24[:n_tr1],A0_s1t,None,eps2_use,jump,B_use)
        gs1t, gs1c = A0_s1t @ br1["w"], A0_s1c @ br1["w"]
        gq1t, gsq1t = fam.eval_val_and_grad_sq(A0_qt, A1_qt, br1["w"])
        gq1c, gsq1c = fam.eval_val_and_grad_sq(A0_qc, A1_qc, br1["w"])
        gr1 = safe_g_range(br1["g_range"])
        L1 = br1["L_g"] if eps2_use > 0 else 0.0
        b1 = br1["beta_g"] if eps2_use > 0 else 0.0
        flip_pad1 = (gr1[1] - gr1[0]) * jump

        c1 = certify_archival_s1_coupled(
            "chi2_zeroslack", h24[n_tr1:], gs1c, gq1c, gsq1c,
            h24[:n_tr1], gs1t, gq1t, gsq1t,
            gr1, L1, b1, B_use, 0.0, eps_single,
            transport_mode=br1["mode"], alphas=alphas_use, h_bounds=(0.0, 1.0),
        )

        # Matched-assumption asymptotic split FLCI (Armstrong-Kolesar on identical 24k x 1 bridge!)
        r_fl = h24[n_tr1:] - gs1c
        mu_fl = float(np.mean(r_fl) + np.mean(gq1c))
        se_fl = float(np.sqrt(np.var(r_fl, ddof=1) / len(r_fl) + np.var(gq1c, ddof=1) / len(gq1c)))
        bias_pri = B_use * float(np.std(r_fl, ddof=1))
        if eps_single > 0:
            rms_g = float(np.sqrt(max(float(np.mean(gsq1c)), 1e-10)))
            aQ = eps_single / max(rms_g, 1e-4)
            bias_det = 0.5 * aQ * float(np.mean(gsq1c)) + (0.5 / max(aQ, 1e-8) + 0.5 * b1) * (eps_single ** 2) + flip_pad1
        else:
            bias_det = 0.0
        b_tot = bias_pri + bias_det
        hw_fl = float(ak_cv(b_tot / max(se_fl, 1e-12), alpha_main) * se_fl)
        lo_fl_1s = float(mu_fl - (b_tot + 1.6448536 * se_fl))

        res = {
            "k2_lo": max(0.0, c2[alpha_main]["lo"] - flip_pad) * sc,
            "k2_hi": min(1.0, c2[alpha_main]["hi"] + flip_pad) * sc,
            "k2_w": (min(1.0, c2[alpha_main]["hi"] + flip_pad) - max(0.0, c2[alpha_main]["lo"] - flip_pad)) * sc,
            "k1_lo": max(0.0, c1[alpha_main]["lo"] - flip_pad1) * sc,
            "k1_hi": min(1.0, c1[alpha_main]["hi"] + flip_pad1) * sc,
            "k1_w": (min(1.0, c1[alpha_main]["hi"] + flip_pad1) - max(0.0, c1[alpha_main]["lo"] - flip_pad1)) * sc,
            "fl_lo": max(0.0, mu_fl - hw_fl) * sc,
            "fl_hi": min(1.0, mu_fl + hw_fl) * sc,
            "fl_w": (min(1.0, mu_fl + hw_fl) - max(0.0, mu_fl - hw_fl)) * sc,
        }
        if tmode=="w2" and alpha_main==.04:
            res.update(fallback_k1=zero_single,fallback_k2=zero_pair)
        if 0.10 in alphas_use:
            res["k2_lo_1s"] = max(0.0, c2[0.10]["lo"] - flip_pad) * sc
            res["k1_lo_1s"] = max(0.0, c1[0.10]["lo"] - flip_pad1) * sc
            res["fl_lo_1s"] = max(0.0, lo_fl_1s) * sc
        return res

    trial_out = {
        "crn_meta": {
            "eps2_plug": eps2_plug, "eps2_bet_d1": eps2_bet1, "eps2_bet_d2": eps2_bet2,
            "flip_rate": flip_rate, "n_ex_d1": cal1["n_exceed"], "n_ex_d2": cal2["n_exceed"],
            "d1": cal1, "d2": cal2,
        },
        "r1": {}, "r2": {}, "r3": {}, "r4": {}, "r5_plug": {}, "r5_bet1": {}, "r5_bet2": {}, "r5_r1_bet1": {},
    }

    # All 5 observables on R1, R3, R4 (for cross-engine blind scaling + R4 exclusion flips!)
    for oname in OBS_LIST:
        trial_out["r1"][oname] = run_scenario(Yr1, Hr1, oname, B_val, 0.0, "zero", alphas_use=(0.05, 0.10))
        trial_out["r3"][oname] = run_scenario(Yr3, Hr3, oname, B_val, 0.0, "zero", alphas_use=(0.05, 0.10))
        trial_out["r4"][oname] = run_scenario(Yr4, Hr4, oname, B_val, 0.0, "zero", alphas_use=(0.05, 0.10))

    # R2 (A14) and R5 (+2.5% JES CRN) on flagship mass observables (m_J, m_SD)
    for oname in ("mean_mass", "mean_mSD"):
        trial_out["r2"][oname] = run_scenario(Yr2, Hr2, oname, B_val, 0.0, "zero", alphas_use=(0.05,))
    # Rebuild training designs only for shifted scenarios. Keep R1-R4 unchanged.
    fam = C2FlatAdditiveSpline.create(Y12_1[:n_tr2][H12_1[:n_tr2]], sd_y=sd_crn)
    A0_1t, A1_1t, A2_1t = absorbing_design_mats(fam, Y12_1[:n_tr2], H12_1[:n_tr2], True)
    A0_2t, _, _ = absorbing_design_mats(fam, Y12_2[:n_tr2], H12_2[:n_tr2], False)
    A0_1c, _, _ = absorbing_design_mats(fam, Y12_1[n_tr2:], H12_1[n_tr2:], False)
    A0_2c, _, _ = absorbing_design_mats(fam, Y12_2[n_tr2:], H12_2[n_tr2:], False)
    gram_k2 = fam.precompute_training_gram_k2(A0_1t, A0_2t, A1_1t, A2_1t)

    A0_s1t, A1_s1t, A2_s1t = absorbing_design_mats(fam, Y24[:n_tr1], H24[:n_tr1], True)
    A0_s1c, _, _ = absorbing_design_mats(fam, Y24[n_tr1:], H24[n_tr1:], False)
    gram_k1 = fam.precompute_training_gram_k1(A0_s1t, A1_s1t, A2_s1t)

    for oname in ("mean_mass", "mean_mSD"):
        trial_out["r5_plug"][oname] = run_scenario(Yr5, Hr5, oname, B_val, eps2_plug, "w2", alphas_use=(0.05,), jump=flip_rate)
        trial_out["r5_bet1"][oname] = run_scenario(Yr5, Hr5, oname, B_val, eps2_bet1, "w2", alphas_use=(0.04,), jump=cal1["exception_hi"])
        trial_out["r5_bet2"][oname] = run_scenario(Yr5, Hr5, oname, B_val, eps2_bet2, "w2", alphas_use=(0.04,), jump=cal2["exception_hi"])
        trial_out["r5_r1_bet1"][oname] = run_scenario(Yr5_r1, Hr5_r1, oname, B_val, eps2_bet1, "w2", alphas_use=(0.04,), jump=cal1["exception_hi"])

    return tr, jn, mu, trial_out


def main():
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=== STAGE C: VALIDATING GEANT4 SHARDS OR MERGED CACHES ===")
    nom = merge_dataset("g4_py8_nom_32k", str(STAGE_B / "py8_nom_32k" / "nom_*.tsv"), 320, is_pair=True)
    hw7 = merge_dataset("g4_hw7_pair_10k", str(STAGE_B / "hw7_pair_10k" / "hw7_*.tsv"), 100, is_pair=True)
    r1  = merge_dataset("g4_py8_r1_10k", str(STAGE_B / "py8_r1_10k" / "r1_*.tsv"), 50, is_pair=False)
    zw  = merge_dataset("g4_py8_zw_5k", str(STAGE_B / "py8_zw_5k" / "zw_*.tsv"), 25, is_pair=False)
    a14 = merge_dataset("g4_py8_a14_5k", str(STAGE_B / "py8_a14_5k" / "a14_*.tsv"), 25, is_pair=False)

    print("\n=== PART 0: CPU LEDGER, CUT INVARIANCE, & MINBIAS CONVERGENCE ===")
    pool_audit = audit_pools(dict(nom=nom, hw7=hw7, r1=r1, zw=zw, a14=a14))
    part0 = audit_cpu_and_p0()
    part0["provenance"] = pool_audit
    c = part0["cpu_ledger"]
    print(f"CPU Ledger ({c['n_b1_logs']} shards, {c['total_b1_g4_calls']} G4 calls): "
          f"Py8={c['pythia8_ms_per_ev_mean']:.2f} ms, G4={c['geant4_s_per_call_mean']:.3f} s -> "
          f"ratio={c['ratio_g4_over_py8']:.1f}x (gen share={c['generator_share_pct']:.2f}%)")

    print("\n=== PART 1: PYTHIA8->HERWIG7 MISMATCH & HELD-OUT GEANT4 WITNESS B ===")
    part1 = run_part1_mismatch_and_witness(nom, hw7, a14, r1, zw)
    for k, v in part1["div_6d"].items():
        print(f"  6D div {k}: B_chi2_6d={v['B_chi2_6d']:.3f}, B_kl_6d={v['B_kl_6d']:.3f}")
    for jn in ("pf", "calo"):
        w465 = part1["witness_b_geant4"][jn]["B_0.465"]
        w376 = part1["witness_b_geant4"][jn]["B_0.376"]
        print(f"  Witness B [{jn}] B=0.465: Delta_true={w465['delta_true_gev']:.2f} GeV, "
              f"Draw2_reco_shift={w465['delta_reco_draw2_gev']:+.2f} GeV, "
              f"AUC(GBDT/MLP)={w465['auc_gbdt_draw2']:.3f}/{w465['auc_mlp_draw2']:.3f} "
              f"(pos ctrl HW7 AUC={part1['witness_b_geant4'][jn]['pos_ctrl_hw7_auc']:.3f}) | "
              f"B=0.376: Delta_true={w376['delta_true_gev']:.2f} GeV, AUC={w376['auc_gbdt_draw2']:.3f}")

    print("\n=== PART 2: EXACT 2x2 ORTHOGONAL ANOVA & DISJOINT PILOT RHO ===")
    n_pilot = 2000
    part2 = run_part2_anova_and_pilot(nom, hw7, n_pilot=n_pilot)
    for jn in ("pf", "calo"):
        print(f"\n  [ANOVA Py8 m_J, {jn}]")
        for mu in (0, 40, 140, 200):
            r = part2["full_anova_py8"][f"{jn}_mu{mu}_mean_mass"]
            rp = part2["pilot_rho_py8"][f"{jn}_mu{mu}_mean_mass"]
            print(f"    mu={mu:3d}: A/VS/VB/VSB = {r['A_pct']:5.1f}/{r['VS_pct']:4.1f}/{r['VB_pct']:4.1f}/{r['VSB_pct']:4.1f}% "
                  f"(VSB CI [{r['VSB_ci'][0]:.1f},{r['VSB_ci'][1]:.1f}]%) | "
                  f"rho_full={r['rho']:.3f} {r['rho_ci']}, rho_pilot={rp['rho']:.3f}")

    print("\n=== PART 3 & 4: BLIND EQUAL-BUDGET SHOWDOWN (24k G4 CALLS, 20 TRIALS x 8 REGIMES) ===")
    # Compute exact truth values on the full target pools
    truths = {}
    for oname in OBS_LIST:
        h_r1, sc, _ = eval_obs(r1["X"].astype(np.float64), oname)
        h_r2, _, _ = eval_obs(a14["X"].astype(np.float64), oname)
        h_r3, _, _ = eval_obs(hw7["X"].astype(np.float64), oname)
        h_zw, _, _ = eval_obs(zw["X"].astype(np.float64), oname)
        truths[oname] = {
            "R1_py8": float(h_r1.mean() * sc),
            "R2_a14": float(h_r2.mean() * sc),
            "R3_hw7": float(h_r3.mean() * sc),
            "R4_15w": float((0.85 * h_r1.mean() + 0.15 * h_zw.mean()) * sc),
        }

    tasks = [(tr, jn, jc, mu) for jn, jc in (("pf", "p"), ("calo", "c")) for mu in (0, 40, 140, 200) for tr in range(20)]
    _G.clear()
    _G.update({"nom": nom, "r1": r1, "r2": a14, "r3": hw7, "zw": zw, "n_pilot": n_pilot})
    import multiprocessing as mp
    n_workers = 16  # Polite COW fork pool on login node (0 MB array duplication!)
    print(f"Dispatching {len(tasks)} blind certification jobs across {n_workers} COW-fork workers...", flush=True)
    raw_trials = {}
    ctx = mp.get_context("fork")
    done_cnt = 0
    with ctx.Pool(processes=n_workers) as pool:
        for tr, jn, mu, tout in pool.imap_unordered(_run_blind_trial, tasks):
            tout["trial_id"] = int(tr)
            raw_trials.setdefault(f"{jn}_mu{mu}", []).append(tout)
            done_cnt += 1
            if done_cnt % 20 == 0:
                print(f"  completed {done_cnt}/{len(tasks)} blind trials ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate 20-trial statistics cleanly
    agg = {}
    for key, tlist in sorted(raw_trials.items()):
        tlist.sort(key=lambda row: row["trial_id"])
        require([r["trial_id"] for r in tlist] == list(range(20)), "missing/duplicate trial")
        ent = {
            "calibrations": [row["crn_meta"] for row in tlist],
            "n_trials": len(tlist),
            "crn_eps2_plug": float(np.mean([t["crn_meta"]["eps2_plug"] for t in tlist])),
            "crn_eps2_bet_d1": float(np.mean([t["crn_meta"]["eps2_bet_d1"] for t in tlist])),
            "crn_eps2_bet_d2": float(np.mean([t["crn_meta"]["eps2_bet_d2"] for t in tlist])),
            "crn_flip_rate": float(np.mean([t["crn_meta"]["flip_rate"] for t in tlist])),
            "scenarios": {},
        }
        scen_map = [
            ("r1", OBS_LIST, "R1_py8"),
            ("r3", OBS_LIST, "R3_hw7"),
            ("r4", OBS_LIST, "R4_15w"),
            ("r2", ("mean_mass", "mean_mSD"), "R2_a14"),
            ("r5_plug", ("mean_mass", "mean_mSD"), "R3_hw7"),
            ("r5_bet1", ("mean_mass", "mean_mSD"), "R3_hw7"),
            ("r5_bet2", ("mean_mass", "mean_mSD"), "R3_hw7"),
            ("r5_r1_bet1", ("mean_mass", "mean_mSD"), "R1_py8"),
        ]
        for sc_key, olist, tr_key in scen_map:
            sc_dict = {}
            for oname in olist:
                th = truths[oname][tr_key]
                w2 = np.array([t[sc_key][oname]["k2_w"] for t in tlist])
                w1 = np.array([t[sc_key][oname]["k1_w"] for t in tlist])
                wf = np.array([t[sc_key][oname]["fl_w"] for t in tlist])
                c2 = sum(1 for t in tlist if t[sc_key][oname]["k2_lo"] <= th <= t[sc_key][oname]["k2_hi"])
                c1 = sum(1 for t in tlist if t[sc_key][oname]["k1_lo"] <= th <= t[sc_key][oname]["k1_hi"])
                cf = sum(1 for t in tlist if t[sc_key][oname]["fl_lo"] <= th <= t[sc_key][oname]["fl_hi"])
                rec = {
                    "truth": th,
                    "w_k2": float(w2.mean()), "w_k2_sd": float(w2.std()),
                    "w_k1": float(w1.mean()), "w_k1_sd": float(w1.std()),
                    "w_flci": float(wf.mean()), "w_flci_sd": float(wf.std()),
                    "gain_vs_k1_pct": float(100.0 * (w2.mean() - w1.mean()) / w1.mean()),
                    "gain_vs_flci_pct": float(100.0 * (w2.mean() - wf.mean()) / wf.mean()),
                    "wins_vs_k1": int(np.sum(w2 < w1)),
                    "wins_vs_flci": int(np.sum(w2 < wf)),
                    "cov_k2": int(c2), "cov_k1": int(c1), "cov_flci": int(cf),
                }
                if sc_key == "r4":
                    th_py8 = truths[oname]["R1_py8"]
                    th_hw7 = truths[oname]["R3_hw7"]
                    th_max = max(th_py8, th_hw7)
                    rec["excl_py8_k2"] = sum(1 for t in tlist if t[sc_key][oname]["k2_lo_1s"] > th_py8)
                    rec["excl_py8_k1"] = sum(1 for t in tlist if t[sc_key][oname]["k1_lo_1s"] > th_py8)
                    rec["excl_py8_flci"] = sum(1 for t in tlist if t[sc_key][oname]["fl_lo_1s"] > th_py8)
                    rec["excl_both_k2"] = sum(1 for t in tlist if t[sc_key][oname]["k2_lo_1s"] > th_max)
                    rec["excl_both_k1"] = sum(1 for t in tlist if t[sc_key][oname]["k1_lo_1s"] > th_max)
                    rec["excl_both_flci"] = sum(1 for t in tlist if t[sc_key][oname]["fl_lo_1s"] > th_max)
                sc_dict[oname] = rec
            ent["scenarios"][sc_key] = sc_dict
        agg[key] = ent

        # Print crisp summary line for flagship m_J and m_SD
        r1_m = ent["scenarios"]["r1"]["mean_mass"]
        r1_s = ent["scenarios"]["r1"]["mean_mSD"]
        r5_s = ent["scenarios"]["r5_bet1"]["mean_mSD"]
        r4_m = ent["scenarios"]["r4"]["mean_mass"]
        r4_w = ent["scenarios"]["r4"]["W_2D_smooth"]
        print(f"  [{key:10s}] R1 m_J: k2={r1_m['w_k2']:.2f} vs k1={r1_m['w_k1']:.2f} ({r1_m['gain_vs_k1_pct']:+.1f}%) "
              f"FLCI={r1_m['w_flci']:.2f} ({r1_m['gain_vs_flci_pct']:+.1f}%) cov={r1_m['cov_k2']}/20 | "
              f"m_SD: {r1_s['gain_vs_k1_pct']:+.1f}% vs k1, {r1_s['gain_vs_flci_pct']:+.1f}% vs FLCI | "
              f"R5-bet1 m_SD: {r5_s['gain_vs_k1_pct']:+.1f}% cov={r5_s['cov_k2']}/20 | "
              f"R4 excl(Both m_J / Py8 W2D): k1={r4_m['excl_both_k1']}/{r4_w['excl_py8_k1']}, "
              f"FLCI={r4_m['excl_both_flci']}/{r4_w['excl_py8_flci']} -> k2={r4_m['excl_both_k2']}/{r4_w['excl_py8_k2']}")

    master = {
        "meta": {
            "engine": "Geant4 11.2.0 (FTFP_BERT) + FastJet 3.4.1 + FastJetContrib",
            "n_total_geant4_calls": 127600,
            "n_hard_scatter_calls": 104000,
            "n_minbias_library": 20000,
            "n_p0_audit_calls": 3600,
            "production_cut_mm": 1.0,
            "c_hcal": 126.4436,
            "pt_fid_gev": PT_FID,
            "eta_fid": 2.0,
            "n_pilot_pairs": n_pilot,
            "blind_call_budget": 24000,
            "B_ref": 0.376,
            "elapsed_sec": float(time.time() - t0),
        },
        "truths": truths,
        "part0_p0_audits": part0,
        "part1_mismatch_witness": part1,
        "part2_anova_and_pilot": part2,
        "part3_4_blind_certification": agg,
    }
    master["meta"]["r5_method"] = "fixed-cap pointwise, alpha 0.01 calibration + 0.04 CI, plugin exploratory"
    write_json(OUT_JSON, master)
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> saved {OUT_JSON}")


if __name__ == "__main__":
    main()
