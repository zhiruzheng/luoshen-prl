"""Standalone Linux-clean Core Library for Real C++ k=2 Delphes Unfolding Showdown on INPAC.

Contains exact mathematically verified implementations of:
  1. C2FlatAdditiveSpline (6D globally C^2 flat-tail cubic B-spline with exact analytical bounds)
  2. Conditional-Range LQM k=2 Coupled Betting Certifier (chi2_zeroslack, chi2_nonneg, huber, kl)
     with Exact Local-Gradient W_2 and Global W_1 Detector Transport Bounds
  3. Archival k=1 (Channel J) Coupled Betting Certifier for direct real-C++ k=2 vs k=1 ablation
  4. 6D PairedMM-KL Global Positive-Weight Unbinned Point Estimator (k=2)
  5. 6D PyTorch MLP OmniFold with Independent Cold-Start Data+MC Poisson Bootstrap
  6. 1D IBU with Full Data+MC Poisson Bootstrap

Zero Windows paths, zero external repo dependencies beyond numpy / scipy / torch.
"""
from __future__ import annotations

import gc
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar
from scipy.stats import t as sp_t, wasserstein_distance


# ===========================================================================
# 1. Exact LQM Envelopes (Huber [chi^2 cap Box] & KL)
# ===========================================================================
def huber_phi(z: np.ndarray | float, eta: float, w_lo: float, w_hi: float) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    w_star = np.clip(z_arr / eta, w_lo, w_hi)
    return w_star * z_arr - 0.5 * eta * (w_star * w_star)


def huber_dphi(z: np.ndarray | float, eta: float, w_lo: float, w_hi: float) -> np.ndarray:
    return np.clip(np.asarray(z, dtype=float) / eta, w_lo, w_hi)


def huber_b_eff_sq(B: float, w_lo: float, w_hi: float) -> float:
    if not (np.isfinite(B) and B >= 0 and 0 <= w_lo <= 1.0 <= w_hi):
        raise ValueError("invalid chi-square radius or weight interval")
    if w_lo == 1 or w_hi == 1:
        return 0.0
    return min(B * B, (w_hi - 1.0) * (1.0 - w_lo))


def huber_exact_local_curvature(
    z_hat: np.ndarray,
    z_min: float,
    z_max: float,
    eta: float,
    w_lo: float,
    w_hi: float,
) -> np.ndarray:
    zh = np.asarray(z_hat, dtype=float)
    inv_eta = 1.0 / eta
    L = np.full_like(zh, inv_eta, dtype=float)
    k_lo = eta * w_lo
    k_hi = eta * w_hi
    k_mid = 0.5 * (k_lo + k_hi)

    def _ratio_at(zh_sub: np.ndarray, z_pt: np.ndarray | float) -> np.ndarray:
        z_arr = np.broadcast_to(np.asarray(z_pt, dtype=float), zh_sub.shape)
        dz = z_arr - zh_sub
        num = 2.0 * (
            huber_phi(z_arr, eta, w_lo, w_hi)
            - huber_phi(zh_sub, eta, w_lo, w_hi)
            - huber_dphi(zh_sub, eta, w_lo, w_hi) * dz
        )
        return np.where(np.abs(dz) > 1e-12, np.maximum(0.0, num) / np.maximum(dz * dz, 1e-24), 0.0)

    hi_mask = zh >= k_hi
    if np.any(hi_mask):
        zh_u = zh[hi_mask]
        if z_min >= k_hi:
            L[hi_mask] = 0.0
        else:
            c1 = max(z_min, k_lo)
            r1 = _ratio_at(zh_u, c1)
            if z_min < k_lo:
                z_stat = np.clip(2.0 * k_mid - zh_u, z_min, k_lo)
                r2 = _ratio_at(zh_u, z_min)
                r3 = _ratio_at(zh_u, z_stat)
                L[hi_mask] = np.minimum(inv_eta, np.maximum(r1, np.maximum(r2, r3)))
            else:
                L[hi_mask] = np.minimum(inv_eta, r1)

    lo_mask = zh <= k_lo
    if np.any(lo_mask):
        zh_l = zh[lo_mask]
        if z_max <= k_lo:
            L[lo_mask] = 0.0
        else:
            c1 = min(z_max, k_hi)
            r1 = _ratio_at(zh_l, c1)
            if z_max > k_hi:
                z_stat = np.clip(2.0 * k_mid - zh_l, k_hi, z_max)
                r2 = _ratio_at(zh_l, z_max)
                r3 = _ratio_at(zh_l, z_stat)
                L[lo_mask] = np.minimum(inv_eta, np.maximum(r1, np.maximum(r2, r3)))
            else:
                L[lo_mask] = np.minimum(inv_eta, r1)

    return L


def huber_exact_score_upper_bound(
    z_min: float, z_max: float, a_prop: float, b_prop: float, eta: float, w_lo: float, w_hi: float
) -> float:
    if not (z_min <= a_prop <= b_prop <= z_max + 1e-12):
        raise ValueError('invariant violated: z_min <= a_prop <= b_prop <= z_max + 1e-12')
    a_c = max(z_min, min(a_prop, z_max))
    b_c = max(a_c, min(b_prop, z_max))

    def F_u(u: float, zh: float) -> float:
        return float(
            huber_phi(zh, eta, w_lo, w_hi)
            + huber_dphi(zh, eta, w_lo, w_hi) * (u - zh)
            + 0.5 * ((u - zh) ** 2) / eta
        )

    m_mid = float(huber_phi(0.5 * (z_min + z_max), eta, w_lo, w_hi))
    return max(F_u(z_max, a_c), F_u(z_min, b_c), m_mid)


def kl_psi(z: np.ndarray | float, eta: float) -> np.ndarray:
    return eta * np.exp(np.asarray(z, dtype=float) / eta)


def kl_dpsi(z: np.ndarray | float, eta: float) -> np.ndarray:
    return np.exp(np.asarray(z, dtype=float) / eta)


def kl_exact_local_curvature(z_hat: np.ndarray, z_max: np.ndarray | float, eta: float) -> np.ndarray:
    zh = np.asarray(z_hat, dtype=float)
    zm = np.asarray(z_max, dtype=float)
    dz = zm - zh
    u = dz / eta
    e_zh = np.exp(zh / eta)
    small = np.abs(u) < 1e-4
    u_safe = np.where(small, 1.0, u)
    ratio_exact = 2.0 * (np.expm1(u_safe) - u_safe) / (u_safe * u_safe)
    ratio_taylor = 1.0 + u / 3.0 + (u * u) / 12.0 + (u ** 3) / 60.0
    ratio = np.where(small, ratio_taylor, ratio_exact)
    return (e_zh / eta) * ratio


def kl_exact_score_upper_bound(z_min: float, z_max: float, a_prop: float, b_prop: float, eta: float) -> float:
    if not (z_min <= a_prop <= b_prop <= z_max + 1e-12):
        raise ValueError('invariant violated: z_min <= a_prop <= b_prop <= z_max + 1e-12')
    a_c = max(z_min, min(a_prop, z_max))
    b_c = max(a_c, min(b_prop, z_max))
    c_max = float(kl_psi(z_max, eta))
    c_mid = float(kl_psi(0.5 * (z_min + z_max), eta))
    Lb = float(kl_exact_local_curvature(np.array([b_c]), z_max, eta)[0])
    c_min = float(kl_psi(b_c, eta) + kl_dpsi(b_c, eta) * (z_min - b_c) + 0.5 * Lb * ((z_min - b_c) ** 2))
    return max(c_max, c_min, c_mid)


def _hat_1d(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    if len(knots) == 1:
        return np.ones((len(x), 1), dtype=float)
    xc = np.clip(x, knots[0], knots[-1])
    idx = np.clip(np.searchsorted(knots, xc, side="right") - 1, 0, len(knots) - 2)
    t0, t1 = knots[idx], knots[idx + 1]
    w = (xc - t0) / np.maximum(t1 - t0, 1e-12)
    out = np.zeros((len(x), len(knots)), dtype=float)
    rows = np.arange(len(x))
    out[rows, idx] = 1.0 - w
    out[rows, idx + 1] = w
    return out


def fit_truth_proposal_mhat_6d(X_tr: np.ndarray, gbar_tr: np.ndarray, g_lo: float, g_hi: float):
    """6D truth proposal m_hat(X) ~ E[g(Y) | X] for [Mass, PT, Tau21, mSD, NConst, AbsEta]."""
    n = len(X_tr)
    mu_x = X_tr.mean(0)
    sd_x = np.maximum(X_tr.std(0, ddof=1), 1e-6)
    Xs = (X_tr - mu_x) / sd_x

    qm = np.unique(np.concatenate([
        np.quantile(Xs[:, 0], np.linspace(0.002, 0.998, 22)),
        np.linspace(np.quantile(Xs[:, 0], 0.80), np.quantile(Xs[:, 0], 0.998), 8)[1:-1],
    ]))
    qp = np.unique(np.quantile(Xs[:, 1], np.linspace(0.01, 0.99, 8)))
    qt = np.unique(np.quantile(Xs[:, 2], np.linspace(0.01, 0.99, 10)))
    qsd = np.unique(np.quantile(Xs[:, 3], np.linspace(0.01, 0.99, 10)))
    qn = np.unique(np.quantile(Xs[:, 4], np.linspace(0.01, 0.99, 8)))
    qe = np.unique(np.quantile(Xs[:, 5], np.linspace(0.01, 0.99, 6)))
    qmc = np.unique(np.quantile(Xs[:, 0], np.linspace(0.05, 0.98, 7)))

    def build_psi(X: np.ndarray) -> np.ndarray:
        xn = (X - mu_x) / sd_x
        sm = _hat_1d(xn[:, 0], qm)
        sp = _hat_1d(xn[:, 1], qp)
        st = _hat_1d(xn[:, 2], qt)
        ssd = _hat_1d(xn[:, 3], qsd)
        sn = _hat_1d(xn[:, 4], qn)
        se = _hat_1d(xn[:, 5], qe)
        sm_c = _hat_1d(xn[:, 0], qmc)
        return np.hstack([
            np.ones((len(X), 1)),
            sm, sp, st, ssd, sn, se,
            sm_c * xn[:, 2:3],
            sm_c * xn[:, 3:4],
            sm_c * xn[:, 1:2],
        ])

    Psi = build_psi(X_tr)
    p = Psi.shape[1]
    Pen = 2e-3 * np.eye(p)
    Pen[0, 0] = 0.0
    beta = np.linalg.solve((Psi.T @ Psi) / n + Pen + 1e-7 * np.eye(p), (Psi.T @ gbar_tr) / n)

    def predict(X: np.ndarray) -> np.ndarray:
        return np.clip(build_psi(X) @ beta, g_lo, g_hi)

    return predict


def _prepare_proposal_and_bounds(
    X_tr: np.ndarray,
    h_tr: np.ndarray,
    gY1_tr: np.ndarray,
    gY2_tr: np.ndarray,
    X_cert: np.ndarray,
    h_cert: np.ndarray,
    g_lo: float,
    g_hi: float,
    h_levels: tuple[float, ...] | None,
):
    n_p = int(0.6 * len(h_tr))
    mhat_fn = fit_truth_proposal_mhat_6d(X_tr[:n_p], 0.5 * (gY1_tr[:n_p] + gY2_tr[:n_p]), g_lo, g_hi)
    mh_tv_raw = mhat_fn(X_tr[n_p:])
    mh_ce_raw = mhat_fn(X_cert)
    h_tv, g1_tv, g2_tv = h_tr[n_p:], gY1_tr[n_p:], gY2_tr[n_p:]

    # Support is declared by design. Never infer it from held-out labels.
    if h_levels is not None:
        levels = np.asarray(h_levels, dtype=float)
        if (levels.ndim != 1 or not levels.size or not np.all(np.isfinite(levels))
                or len(np.unique(levels)) != len(levels)
                or not np.all(np.isin(h_tr, levels)) or not np.all(np.isin(h_cert, levels))):
            raise ValueError("observations inconsistent with declared h_levels")
        m_bounds_by_h = {}
        mh_tv = np.clip(mh_tv_raw, g_lo, g_hi)
        mh_ce = np.clip(mh_ce_raw, g_lo, g_hi)
        for hv in h_levels:
            mt = (h_tv == hv)
            mc = (h_cert == hv)
            ma = max(g_lo, float(np.min(mh_tv_raw[mt])) - 0.02) if np.any(mt) else g_lo
            mb = min(g_hi, float(np.max(mh_tv_raw[mt])) + 0.02) if np.any(mt) else g_hi
            ma, mb = min(ma, mb), max(ma, mb)
            m_bounds_by_h[hv] = (ma, mb)
            mh_tv[mt] = np.clip(mh_tv_raw[mt], ma, mb)
            mh_ce[mc] = np.clip(mh_ce_raw[mc], ma, mb)
    else:
        ma = max(g_lo, float(np.min(mh_tv_raw)) - 0.02)
        mb = min(g_hi, float(np.max(mh_tv_raw)) + 0.02)
        m_bounds_by_h = None
        mh_tv = np.clip(mh_tv_raw, ma, mb)
        mh_ce = np.clip(mh_ce_raw, ma, mb)

    prop_mse_tv = max(0.0, float(np.mean((g1_tv - mh_tv) * (g2_tv - mh_tv))))
    return h_tv, g1_tv, g2_tv, mh_tv, mh_ce, m_bounds_by_h, prop_mse_tv


def _eval_huber_scores(
    h, mh, g1, g2, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta, w_lo, w_hi
):
    zh = s * (h - mh) - t
    Z1 = s * (h - g1) - t
    Z2 = s * (h - g2) - t
    if m_bounds_by_h is not None:
        L = np.empty_like(zh)
        M_S = -np.inf
        for hv, (ma, mb) in m_bounds_by_h.items():
            zm = (hv - g_hi - t) if s > 0 else (-hv + g_lo - t)
            zx = (hv - g_lo - t) if s > 0 else (-hv + g_hi - t)
            ap = (hv - mb - t) if s > 0 else (-hv + ma - t)
            bp = (hv - ma - t) if s > 0 else (-hv + mb - t)
            mask = (h == hv)
            if np.any(mask):
                L[mask] = huber_exact_local_curvature(zh[mask], zm, zx, eta, w_lo, w_hi)
            M_S = max(M_S, huber_exact_score_upper_bound(zm, zx, ap, bp, eta, w_lo, w_hi))
    else:
        h_lo, h_hi = h_bounds
        zm = ((h_lo - g_hi) if s > 0 else (-h_hi + g_lo)) - t
        zx = ((h_hi - g_lo) if s > 0 else (-h_lo + g_hi)) - t
        L = huber_exact_local_curvature(zh, zm, zx, eta, w_lo, w_hi)
        M_S = huber_exact_score_upper_bound(zm, zx, zm, zx, eta, w_lo, w_hi)
    phi_v = huber_phi(zh, eta, w_lo, w_hi)
    S = phi_v + huber_dphi(zh, eta, w_lo, w_hi) * (0.5 * (Z1 + Z2) - zh) + 0.5 * L * (Z1 - zh) * (Z2 - zh)
    return S, phi_v, L, M_S


def _eval_kl_scores(h, mh, g1, g2, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta):
    zh = s * (h - mh) - t
    Z1 = s * (h - g1) - t
    Z2 = s * (h - g2) - t
    if m_bounds_by_h is not None:
        z_max_x = (h - g_lo - t) if s > 0 else (-h + g_hi - t)
        L = kl_exact_local_curvature(zh, z_max_x, eta)
        M_S = -np.inf
        for hv, (ma, mb) in m_bounds_by_h.items():
            zm = (hv - g_hi - t) if s > 0 else (-hv + g_lo - t)
            zx = (hv - g_lo - t) if s > 0 else (-hv + g_hi - t)
            ap = (hv - mb - t) if s > 0 else (-hv + ma - t)
            bp = (hv - ma - t) if s > 0 else (-hv + mb - t)
            M_S = max(M_S, kl_exact_score_upper_bound(zm, zx, ap, bp, eta))
    else:
        h_lo, h_hi = h_bounds
        zm = ((h_lo - g_hi) if s > 0 else (-h_hi + g_lo)) - t
        zx = ((h_hi - g_lo) if s > 0 else (-h_lo + g_hi)) - t
        L = kl_exact_local_curvature(zh, zx, eta)
        M_S = kl_exact_score_upper_bound(zm, zx, zm, zx, eta)
    psi_v = kl_psi(zh, eta)
    S = psi_v + kl_dpsi(zh, eta) * (0.5 * (Z1 + Z2) - zh) + 0.5 * L * (Z1 - zh) * (Z2 - zh)
    return S, psi_v, L, M_S


# ===========================================================================
# 2. Globally C^2 Flat-Tail Additive Cubic B-Spline (6D)
# ===========================================================================
class C2FlatAdditiveSpline:
    def __init__(self, sd_y: np.ndarray, knots_list: list[np.ndarray], lo_list: list[float], hi_list: list[float]):
        self.sd_y = np.asarray(sd_y, dtype=float)
        self.knots_list = knots_list
        self.lo_list = lo_list
        self.hi_list = hi_list
        self.d = len(knots_list)
        self.n_full = [len(ks) - 4 for ks in knots_list]
        self.n_red = [nf - 4 for nf in self.n_full]
        self.P_list = []
        for nf, nr in zip(self.n_full, self.n_red):
            if not (nr >= 2):
                raise ValueError('invariant violated: nr >= 2')
            P = np.zeros((nf, nr), dtype=float)
            P[0:3, 0] = 1.0
            for j in range(1, nr - 1):
                P[j + 2, j] = 1.0
            P[-3:, -1] = 1.0
            self.P_list.append(P)
        self.offsets = np.cumsum([0] + self.n_red[:-1]).tolist()
        self.total_dim = int(sum(self.n_red))

        self._spl_0, self._spl_1, self._spl_2 = [], [], []
        for ks, nf in zip(knots_list, self.n_full):
            s0, s1, s2 = [], [], []
            for i in range(nf):
                ce = np.zeros(nf, dtype=float)
                ce[i] = 1.0
                sp = BSpline(ks, ce, 3)
                s0.append(sp)
                s1.append(sp.derivative(1))
                s2.append(sp.derivative(2))
            self._spl_0.append(s0)
            self._spl_1.append(s1)
            self._spl_2.append(s2)

    @classmethod
    def create(cls, Y_ref: np.ndarray, n_inner_per_dim: tuple[int, ...] = (14, 5, 8, 8, 6, 4), sd_y: np.ndarray | None = None):
        Y_ref = np.asarray(Y_ref, dtype=float)
        if (Y_ref.ndim != 2 or Y_ref.shape[0] < 2 or Y_ref.shape[1] != len(n_inner_per_dim)
                or not np.isfinite(Y_ref).all() or any(k < 2 for k in n_inner_per_dim)):
            raise ValueError("invalid spline reference data or knot count")
        if sd_y is not None and (np.shape(sd_y) != (Y_ref.shape[1],)
                                 or not np.isfinite(sd_y).all() or np.any(np.asarray(sd_y) <= 0)):
            raise ValueError("invalid standardization")
        if sd_y is None:
            sd_y = np.maximum(np.std(Y_ref, axis=0, ddof=1), 1e-6)
        else:
            sd_y = np.maximum(np.asarray(sd_y, dtype=float), 1e-6)
        knots_list, lo_list, hi_list = [], [], []
        for d, n_in in enumerate(n_inner_per_dim):
            u = Y_ref[:, d] / sd_y[d]
            lo = float(np.quantile(u, 0.0005))
            hi = float(np.quantile(u, 0.9995))
            inner = np.unique(np.quantile(u, np.linspace(0.02, 0.98, n_in)))
            inner = inner[(inner > lo + 1e-5) & (inner < hi - 1e-5)]
            if len(inner) < 2:
                if hi - lo < 1e-5:
                    lo, hi = lo - 0.5, hi + 0.5
                inner = np.linspace(lo, hi, 4)[1:3]
            ks = np.concatenate([[lo] * 4, inner, [hi] * 4])
            knots_list.append(ks)
            lo_list.append(lo)
            hi_list.append(hi)
        return cls(sd_y, knots_list, lo_list, hi_list)

    def design_mats(self, Y: np.ndarray, need_derivs: bool = True):
        A0_blocks, A1_list, A2_list = [], [], []
        for d in range(self.d):
            u = Y[:, d] / self.sd_y[d]
            lo, hi = self.lo_list[d], self.hi_list[d]
            uc = np.clip(u, lo, hi)
            out = (u < lo) | (u > hi)
            nf = self.n_full[d]
            B0 = np.column_stack([self._spl_0[d][i](uc) for i in range(nf)])
            A0_blocks.append(B0 @ self.P_list[d])
            if need_derivs:
                B1 = np.column_stack([self._spl_1[d][i](uc) for i in range(nf)])
                B2 = np.column_stack([self._spl_2[d][i](uc) for i in range(nf)])
                B1[out, :] = 0.0
                B2[out, :] = 0.0
                A1_list.append(B1 @ self.P_list[d])
                A2_list.append(B2 @ self.P_list[d])
        return np.hstack(A0_blocks), A1_list, A2_list

    def exact_bounds(self, w_red: np.ndarray):
        g_lo_tot, g_hi_tot = 0.0, 0.0
        L_sq_tot = 0.0
        beta_max = 0.0
        for d in range(self.d):
            off, nr = self.offsets[d], self.n_red[d]
            c = self.P_list[d] @ w_red[off : off + nr]
            ks = self.knots_list[d]
            sp = BSpline(ks, c, 3)
            sp1 = sp.derivative(1)
            sp2 = sp.derivative(2)
            uk = np.unique(ks)
            d2_knots = sp2(uk)
            beta_max = max(beta_max, float(np.max(np.abs(d2_knots))))

            crit_1 = list(uk)
            for j in range(len(uk) - 1):
                a, b = uk[j], uk[j + 1]
                v_a, v_b = float(d2_knots[j]), float(d2_knots[j + 1])
                if (v_a < 0.0 < v_b) or (v_b < 0.0 < v_a):
                    crit_1.append(a + (b - a) * (-v_a) / (v_b - v_a))
            L_d = float(np.max(np.abs(sp1(np.array(crit_1)))))
            L_sq_tot += L_d * L_d

            crit_0 = list(uk)
            for j in range(len(uk) - 1):
                a, b = uk[j], uk[j + 1]
                h = b - a
                if h < 1e-12:
                    continue
                g1_a = float(sp1(a))
                g2_a, g2_b = float(d2_knots[j]), float(d2_knots[j + 1])
                qa = 0.5 * (g2_b - g2_a) / h
                qb = g2_a
                qc = g1_a
                if abs(qa) < 1e-14:
                    if abs(qb) > 1e-14:
                        sr = -qc / qb
                        if 0.0 < sr < h:
                            crit_0.append(a + sr)
                else:
                    disc = qb * qb - 4.0 * qa * qc
                    if disc >= 0.0:
                        sq = np.sqrt(disc)
                        for sr in ((-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)):
                            if 0.0 < sr < h:
                                crit_0.append(a + sr)
            g_vals = sp(np.array(crit_0))
            g_lo_tot += float(np.min(g_vals))
            g_hi_tot += float(np.max(g_vals))
        return (g_lo_tot, g_hi_tot), float(np.sqrt(L_sq_tot)), float(beta_max)

    def eval_val_and_grad_sq(self, A0, A1_list, w_red):
        val = A0 @ w_red
        gsq = np.zeros(len(val), dtype=float)
        for d in range(self.d):
            off, nr = self.offsets[d], self.n_red[d]
            gd1 = A1_list[d] @ w_red[off : off + nr]
            gsq += gd1 * gd1
        return val, gsq

    def precompute_training_gram_k2(self, A0_1, A0_2, A1_1, A2_1) -> dict:
        n = len(A0_1)
        H_pair = 0.5 * (A0_1.T @ A0_2 + A0_2.T @ A0_1) / n
        G1_pen = np.zeros((self.total_dim, self.total_dim), dtype=float)
        G2_pen = np.zeros((self.total_dim, self.total_dim), dtype=float)
        for d in range(self.d):
            off, nr = self.offsets[d], self.n_red[d]
            G1_pen[off : off + nr, off : off + nr] = (A1_1[d].T @ A1_1[d]) / n
            G2_pen[off : off + nr, off : off + nr] = (A2_1[d].T @ A2_1[d]) / n
        lam_grid, inv_mats = [], []
        eye = np.eye(self.total_dim)
        for lam2 in (2e-5, 1e-4, 5e-4, 2.5e-3, 1.2e-2, 5e-2, 2e-1):
            for lam1 in (0.0, 2e-3, 1.2e-2, 5e-2):
                H = H_pair + lam1 * G1_pen + lam2 * G2_pen + 1e-6 * eye
                ev, V = np.linalg.eigh(H)
                H_inv = (V / np.maximum(ev, 1e-6)) @ V.T
                lam_grid.append((lam1, lam2))
                inv_mats.append(H_inv)
        return {"lam_grid": lam_grid, "inv_mats": inv_mats}

    def precompute_training_gram_k1(self, A0_1, A1_1, A2_1) -> dict:
        n = len(A0_1)
        H_s1 = (A0_1.T @ A0_1) / n
        G1_pen = np.zeros((self.total_dim, self.total_dim), dtype=float)
        G2_pen = np.zeros((self.total_dim, self.total_dim), dtype=float)
        for d in range(self.d):
            off, nr = self.offsets[d], self.n_red[d]
            G1_pen[off : off + nr, off : off + nr] = (A1_1[d].T @ A1_1[d]) / n
            G2_pen[off : off + nr, off : off + nr] = (A2_1[d].T @ A2_1[d]) / n
        lam_grid, inv_mats = [], []
        eye = np.eye(self.total_dim)
        for lam2 in (2e-5, 1e-4, 5e-4, 2.5e-3, 1.2e-2, 5e-2, 2e-1):
            for lam1 in (0.0, 2e-3, 1.2e-2, 5e-2):
                H = H_s1 + lam1 * G1_pen + lam2 * G2_pen + 1e-6 * eye
                ev, V = np.linalg.eigh(H)
                H_inv = (V / np.maximum(ev, 1e-6)) @ V.T
                lam_grid.append((lam1, lam2))
                inv_mats.append(H_inv)
        return {"lam_grid": lam_grid, "inv_mats": inv_mats}

    def fit_paired_bridge(
        self, h_tr, A0_1_tr, A0_2_tr, A0_obs_tr, A1_obs_tr, gram_cache,
        B, eps1, eps2, transport_mode="auto", m_cert=12000, nQ_cert=9000, alpha=0.05
    ):
        transport_mode = _resolve_transport(transport_mode, eps1, eps2, fitting=True)
        n = len(h_tr)
        n_f = int(0.65 * n)
        A1_f, A2_f, h_f = A0_1_tr[:n_f], A0_2_tr[:n_f], h_tr[:n_f]
        A1_v, A2_v, h_v = A0_1_tr[n_f:], A0_2_tr[n_f:], h_tr[n_f:]
        rhs = 0.5 * (A1_f.T @ h_f + A2_f.T @ h_f) / n_f
        log_inv_d = float(np.log(2.0 / max(alpha, 1e-6)))
        z_bet = float(np.sqrt(2.0 * log_inv_d))

        best_obj, best_res = np.inf, None
        for (lam1, lam2), H_inv in zip(gram_cache["lam_grid"], gram_cache["inv_mats"]):
            w = H_inv @ rhs
            g_range, Lg, bg = self.exact_bounds(w)
            rg = g_range[1] - g_range[0]
            if not np.isfinite(rg) or rg > 25.0:
                continue
            g1_v, g2_v = A1_v @ w, A2_v @ w
            e_r2 = float(np.mean((h_v - g1_v) * (h_v - g2_v)))
            e_r = float(np.mean(h_v - 0.5 * (g1_v + g2_v)))
            sd_r = float(np.sqrt(max(0.0, e_r2 - e_r * e_r)))

            g_obs_v, gsq_obs = self.eval_val_and_grad_sq(A0_obs_tr, A1_obs_tr, w)
            var_g = float(np.var(g_obs_v, ddof=1))
            var_r1 = float(np.var(h_v - 0.5 * (g1_v + g2_v), ddof=1))
            a_prx = B / max(2.0 * max(sd_r, 0.04), 1e-6)
            var_q = (a_prx ** 2) * float(np.mean(((h_v - g1_v - e_r) * (h_v - g2_v - e_r)) ** 2))
            fs_var = z_bet * np.sqrt(var_g / max(nQ_cert, 1) + (var_r1 + var_q) / max(m_cert, 1))
            M_S_prx = (1.0 + rg) + a_prx * ((1.0 + rg) ** 2)
            fs_cap = (log_inv_d / 0.95) * max(rg / max(nQ_cert, 1), M_S_prx / max(m_cert, 1))

            rms_grad = float(np.sqrt(np.mean(gsq_obs)))
            pen_w1 = eps1 * Lg
            pen_w2 = rms_grad * eps2 + 0.5 * bg * (eps2 ** 2)
            if transport_mode == "zero":
                chosen_mode, pen_det = "zero", 0.0
            elif transport_mode == "w1":
                chosen_mode, pen_det = "w1", pen_w1
            elif transport_mode == "w2":
                chosen_mode, pen_det = "w2", pen_w2
            else:
                if pen_w2 <= pen_w1:
                    chosen_mode, pen_det = "w2", pen_w2
                else:
                    chosen_mode, pen_det = "w1", pen_w1

            obj = B * sd_r + pen_det + fs_var + fs_cap
            if obj < best_obj:
                best_obj = obj
                best_res = {
                    "w": w, "g_range": g_range, "L_g": Lg, "beta_g": bg,
                    "mode": chosen_mode, "rms_grad_tr": rms_grad, "lam": (lam1, lam2),
                }
        if best_res is None:
            w = gram_cache["inv_mats"][-1] @ rhs
            g_range, Lg, bg = self.exact_bounds(w)
            _, gsq_obs = self.eval_val_and_grad_sq(A0_obs_tr, A1_obs_tr, w)
            best_res = {
                "w": w, "g_range": g_range, "L_g": Lg, "beta_g": bg,
                "mode": "w2" if transport_mode == "auto" else transport_mode,
                "rms_grad_tr": float(np.sqrt(np.mean(gsq_obs))), "lam": gram_cache["lam_grid"][-1],
            }
        return best_res

    def fit_s1_bridge(
        self, h_tr, A0_tr, A0_obs_tr, A1_obs_tr, gram_cache,
        B, eps1, eps2, transport_mode="auto", m_cert=24000, nQ_cert=9000, alpha=0.05
    ):
        transport_mode = _resolve_transport(transport_mode, eps1, eps2, fitting=True)
        n = len(h_tr)
        n_f = int(0.65 * n)
        A_f, h_f = A0_tr[:n_f], h_tr[:n_f]
        A_v, h_v = A0_tr[n_f:], h_tr[n_f:]
        rhs = (A_f.T @ h_f) / n_f
        log_inv_d = float(np.log(2.0 / max(alpha, 1e-6)))
        z_bet = float(np.sqrt(2.0 * log_inv_d))

        best_obj, best_res = np.inf, None
        for (lam1, lam2), H_inv in zip(gram_cache["lam_grid"], gram_cache["inv_mats"]):
            w = H_inv @ rhs
            g_range, Lg, bg = self.exact_bounds(w)
            rg = g_range[1] - g_range[0]
            if not np.isfinite(rg) or rg > 25.0:
                continue
            r_v = h_v - (A_v @ w)
            sd_r = float(np.std(r_v, ddof=1))
            g_obs_v, gsq_obs = self.eval_val_and_grad_sq(A0_obs_tr, A1_obs_tr, w)
            var_g = float(np.var(g_obs_v, ddof=1))
            rms_grad = float(np.sqrt(np.mean(gsq_obs)))

            a_prx = B / max(2.0 * max(sd_r, 0.02), 1e-6)
            var_S_prx = float(np.var(r_v + a_prx * ((r_v - np.mean(r_v)) ** 2), ddof=1))
            fs_var = z_bet * np.sqrt(var_g / max(nQ_cert, 1) + var_S_prx / max(m_cert, 1))
            M_S_prx = (1.0 + rg) + a_prx * ((1.0 + rg) ** 2)
            fs_cap = (log_inv_d / 0.95) * max(rg / max(nQ_cert, 1), M_S_prx / max(m_cert, 1))

            pen_w1 = eps1 * Lg
            pen_w2 = rms_grad * eps2 + 0.5 * bg * (eps2 ** 2)
            if transport_mode == "zero":
                chosen_mode, pen_det = "zero", 0.0
            elif transport_mode == "w1":
                chosen_mode, pen_det = "w1", pen_w1
            elif transport_mode == "w2":
                chosen_mode, pen_det = "w2", pen_w2
            else:
                chosen_mode, pen_det = ("w2", pen_w2) if pen_w2 <= pen_w1 else ("w1", pen_w1)

            obj = B * sd_r + pen_det + fs_var + fs_cap
            if obj < best_obj:
                best_obj = obj
                best_res = {
                    "w": w, "g_range": g_range, "L_g": Lg, "beta_g": bg,
                    "mode": chosen_mode, "rms_grad_tr": rms_grad, "lam": (lam1, lam2),
                }
        if best_res is None:
            raise ArithmeticError("no valid k=1 bridge found")
        return best_res


# ===========================================================================
# 3. Unified k=2 AND Archival k=1 Coupled Betting Certifiers
# ===========================================================================
def _resolve_transport(mode, eps1, eps2, fitting=False):
    if mode not in ("zero", "w1", "w2", "auto") or (mode == "auto" and not fitting):
        raise ValueError("specify a known, frozen transport mode for certification")
    if not np.isfinite([eps1, eps2]).all() or min(eps1, eps2) < 0:
        raise ValueError("invalid transport radius")
    if eps1 == eps2 == 0:
        return "zero"
    if mode == "auto":
        return "w1" if eps2 == 0 else ("w2" if eps1 == 0 else "auto")
    if mode == "zero" or (mode == "w1" and eps1 == 0) or (mode == "w2" and eps2 == 0):
        raise ValueError("active transport radius does not match mode")
    return mode


def _validate_protocol(c):
    mode = _resolve_transport(c["transport_mode"], c["eps1"], c["eps2"])
    if c["prior"] not in ("chi2_nonneg", "chi2_zeroslack", "huber", "kl"):
        raise ValueError("unknown prior")
    if c["prior"] == "kl":
        if c["B_kl"] is None or not np.isfinite(c["B_kl"]) or c["B_kl"] < 0:
            raise ValueError("invalid KL radius")
    for k in ("B", "L_g", "beta_g"):
        if not np.isfinite(c[k]) or c[k] < 0:
            raise ValueError("invalid "+k)
    alphas = tuple(c["alphas"])
    if not alphas or any(not (0 < x < 1) for x in alphas) or len(set(alphas)) != len(alphas):
        raise ValueError("invalid tail allocation")
    for k in ("g_range", "h_bounds"):
        lo, hi = c[k]
        if not np.all(np.isfinite([lo, hi])) or lo > hi:
            raise ValueError("invalid "+k)
    def vector(key, n, lo, hi):
        v = c[key]
        if (not isinstance(v, np.ndarray) or v.shape != (n,) or n == 0
                or not np.isfinite(v).all() or np.any(v < lo - 1e-10)
                or np.any(v > hi + 1e-10)):
            raise ValueError("invalid vector, length or declared support for "+key)
    for suffix in ("_tr", "_cert"):
        n, q = len(c["h"+suffix]), len(c["gY_obs"+suffix])
        if suffix == "_tr" and (n < 5 or q < 2):
            raise ValueError("insufficient training data")
        vector("h"+suffix, n, *c["h_bounds"])
        for k in ("gY", "gY1", "gY2"):
            if k+suffix in c:
                vector(k+suffix, n, *c["g_range"])
        vector("gY_obs"+suffix, q, *c["g_range"])
        vector("gsq_obs"+suffix, q, 0.0, c["L_g"]**2 if mode == "w2" else np.inf)
    if "X_tr" in c and c["prior"] != "chi2_zeroslack":
        for suffix in ("_tr", "_cert"):
            x = c["X"+suffix]
            if x.ndim != 2 or x.shape[0] != len(c["h"+suffix]) or x.shape[1] < 6 or not np.isfinite(x).all():
                raise ValueError("invalid truth design")
    return mode, alphas


def _checked_interval(endpoints, h_lo, h_hi):
    if not np.isfinite(list(endpoints.values())).all():
        raise ArithmeticError("nonfinite confidence endpoint")
    lo = max(h_lo, -endpoints["lower"])
    hi = min(h_hi, endpoints["upper"])
    if hi < lo:
        raise ArithmeticError("empty confidence set; investigate, do not count as zero width")
    return {"lo": lo, "hi": hi, "width": hi - lo}


def _build_obs_score(g_obs, gsq_obs, g_range, L_g, beta_g, s, eps1, eps2, mode, alpha_Q):
    g_s_max = g_range[1] if s > 0 else -g_range[0]
    mode = _resolve_transport(mode, eps1, eps2)
    if mode == "zero":
        return s * g_obs, g_s_max, 0.0
    if mode == "w1":
        return s * g_obs, g_s_max, eps1 * L_g
    if not np.isfinite(alpha_Q) or alpha_Q <= 0:
        raise ValueError("W2 needs a strictly positive tuning coefficient")
    G_s = s * g_obs + 0.5 * alpha_Q * gsq_obs
    M_Gs = g_s_max + 0.5 * alpha_Q * (L_g ** 2)
    det_c = (0.5 / alpha_Q + 0.5 * beta_g) * (eps2 ** 2)
    return G_s, M_Gs, det_c


def _quadratic_candidates(r1, r2, center, B, half_range, m, delta):
    """Common TRAINING-only grid. For a single draw set r2=r1.

    Cross moment and mean square use the same denominator and numerical floor.
    The extra candidate balances B^2/(4a) with the leading finite-sample
    betting cap a*half_range^2*log(1/delta)/(0.95*m) as the variance vanishes.
    It is selected using the same training criterion as the original grid.
    """
    moment = float(np.mean((r1-center)*(r2-center)))
    var = max(moment,1e-5)
    base = B/(2*np.sqrt(var))
    finite = B/(2*np.sqrt(var+half_range**2*np.log(1/delta)/(.95*m)))
    return tuple(max(1e-4,base*v) for v in (.5,.75,1.,1.35,1.8))+(max(1e-4,finite),)


def _tune_coupled_bet_general(S_tr, c_S, M_S, G_obs_tr, M_Gs, m_cert, nQ_cert, delta):
    c_S_safe = min(c_S, M_S - 1e-6)
    c_Q = min(float(np.mean(G_obs_tr)), M_Gs - 1e-6)
    var_S = float(np.var(S_tr, ddof=1))
    var_Q = float(np.var(G_obs_tr, ddof=1))
    V_tot = var_S + (m_cert / max(nQ_cert, 1)) * var_Q
    b_opt = np.sqrt(2.0 * np.log(1.0 / delta) / max(m_cert * V_tot, 1e-12))
    sim_gap = max(M_S - c_S_safe, 1e-12)
    obs_gap = max(M_Gs - c_Q, 1e-12)
    b_cap = min(0.95 / sim_gap, 0.95 * nQ_cert / (m_cert * obs_gap))
    b = float(min(b_opt, b_cap))
    D = m_cert * b
    u_cap = max(b * sim_gap, (D / max(nQ_cert, 1)) * obs_gap)
    bar_mult = 1.0 / max(1.0 - 0.5 * u_cap, 0.25)
    pred_extra = c_S_safe + c_Q + np.log(1.0 / delta) / max(D, 1e-12) + 0.5 * b * V_tot * bar_mult
    return b, c_S_safe, c_Q, pred_extra


def certify_unified_k2(
    prior: str,
    X_cert, h_cert, gY1_cert, gY2_cert, gY_obs_cert, gsq_obs_cert,
    X_tr, h_tr, gY1_tr, gY2_tr, gY_obs_tr, gsq_obs_tr,
    g_range, L_g, beta_g, B, eps1, eps2,
    transport_mode="w2", B_kl=None, w_lo=0.0, w_hi=1e6,
    alphas=(0.05,), h_bounds=(0.0, 1.0), h_levels=None,
) -> dict:
    transport_mode, alphas = _validate_protocol(locals())
    m, nQ = len(h_cert), len(gY_obs_cert)
    g_lo, g_hi = g_range
    h_lo, h_hi = h_bounds
    rms_g_tr = float(np.sqrt(max(float(np.mean(gsq_obs_tr)), 1e-10)))
    alpha_Q_base = eps2 / max(rms_g_tr, 1e-4) if (transport_mode == "w2" and eps2 > 0) else 0.0

    if prior != "chi2_zeroslack":
        h_tv, g1_tv, g2_tv, mh_tv, mh_ce, m_bounds_by_h, prop_mse_tv = _prepare_proposal_and_bounds(
            X_tr, h_tr, gY1_tr, gY2_tr, X_cert, h_cert, g_lo, g_hi, h_levels
        )
    else:
        h_tv = g1_tv = g2_tv = mh_tv = mh_ce = m_bounds_by_h = prop_mse_tv = None

    w_lo_eff, w_hi_eff = (0.0, np.inf) if prior == "chi2_nonneg" else (w_lo, w_hi)
    results_by_alpha = {}

    for alpha in alphas:
        delta = alpha / 2.0
        endpoints = {}
        for sname, s in (("upper", 1.0), ("lower", -1.0)):
            G_obs_tr, M_Gs, det_c = _build_obs_score(
                gY_obs_tr, gsq_obs_tr, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q_base
            )
            G_obs_ce, M_Gs_ce, det_c_ce = _build_obs_score(
                gY_obs_cert, gsq_obs_cert, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q_base
            )
            if not (abs(M_Gs - M_Gs_ce) < 1e-12 and np.all(G_obs_ce <= M_Gs + 1e-10)):
                raise ValueError('invariant violated: abs(M_Gs - M_Gs_ce) < 1e-12 and np.all(G_obs_ce <= M_Gs + 1e-10)')

            if prior == "chi2_zeroslack":
                R1_tr, R2_tr = s * (h_tr - gY1_tr), s * (h_tr - gY2_tr)
                R1_ce, R2_ce = s * (h_cert - gY1_cert), s * (h_cert - gY2_cert)
                R_min = (h_lo - g_hi) if s > 0 else (-h_hi + g_lo)
                R_max = (h_hi - g_lo) if s > 0 else (-h_lo + g_hi)
                mu_tr = float(np.clip(0.5 * np.mean(R1_tr + R2_tr), R_min, R_max))
                H_R = max(R_max - mu_tr, mu_tr - R_min)
                best_pred, best_cfg = np.inf, None
                for a in _quadratic_candidates(R1_tr,R2_tr,mu_tr,B,H_R,m,delta):
                    S_tr = 0.5 * (R1_tr + R2_tr) + a * (R1_tr - mu_tr) * (R2_tr - mu_tr)
                    M_S = R_max + a * (H_R ** 2)
                    b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + (B * B) / (4.0 * a) + pe
                    if pred < best_pred:
                        best_pred, best_cfg = pred, (a, b, c_S_s, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                a, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce = 0.5 * (R1_ce + R2_ce) + a * (R1_ce - mu_tr) * (R2_ce - mu_tr)
                if not (np.all(S_ce <= M_S + 1e-10)):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-10)')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + (B * B) / (4.0 * a) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D

            elif prior in ("chi2_nonneg", "huber"):
                B_eff2 = huber_b_eff_sq(B, w_lo_eff, w_hi_eff)
                rh_tv = s * (h_tv - mh_tv)
                rh_min, rh_max = float(rh_tv.min()), float(rh_tv.max())
                best_pred, best_cfg = np.inf, None
                for eta in np.geomspace(0.015, 4.5, 18):
                    eta = float(eta)
                    res_t = minimize_scalar(
                        lambda tt: tt + float(np.mean(huber_phi(rh_tv - tt, eta, w_lo_eff, w_hi_eff))),
                        bounds=(rh_min - 2.0 * eta - 0.5, rh_max + 0.5), method="bounded",
                    )
                    t = float(res_t.x)
                    S_tv, phi_tv, L_tv, M_S = _eval_huber_scores(
                        h_tv, mh_tv, g1_tv, g2_tv, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta, w_lo_eff, w_hi_eff
                    )
                    mu_phi = float(np.mean(phi_tv))
                    lqm_bias = 0.5 * float(np.mean(L_tv)) * prop_mse_tv
                    obs_diff = float(np.mean(S_tv)) - mu_phi
                    se_diff = float(np.std(S_tv - phi_tv, ddof=1)) / np.sqrt(max(len(S_tv), 1))
                    c_S_raw = mu_phi + (max(lqm_bias, obs_diff - 0.5 * se_diff) if obs_diff > 0.0 else lqm_bias)
                    b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tv, c_S_raw, M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + t + 0.5 * eta * (1.0 + B_eff2) + pe
                    if pred < best_pred:
                        best_pred, best_cfg = pred, (t, eta, b, c_S_s, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                t, eta, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce, _, _, _ = _eval_huber_scores(
                    h_cert, mh_ce, gY1_cert, gY2_cert, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta, w_lo_eff, w_hi_eff
                )
                if not (np.all(S_ce <= M_S + 1e-10)):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-10)')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + t + 0.5 * eta * (1.0 + B_eff2) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D

            elif prior == "kl":
                if not (B_kl is not None):
                    raise ValueError('invariant violated: B_kl is not None')
                rh_tv = s * (h_tv - mh_tv)
                rm = float(np.max(rh_tv))
                best_pred, best_cfg = np.inf, None
                for eta in np.geomspace(0.10, 12.0, 24):
                    eta = float(eta)
                    t = rm + eta * float(np.log(np.mean(np.exp((rh_tv - rm) / eta))))
                    if m_bounds_by_h is not None:
                        z_max_all = max((hv - g_lo - t) if s > 0 else (-hv + g_hi - t) for hv in m_bounds_by_h)
                    else:
                        z_max_all = ((h_hi - g_lo) if s > 0 else (-h_lo + g_hi)) - t
                    if z_max_all / eta > 10.0 and best_cfg is not None:
                        continue
                    if z_max_all / eta > 14.0:
                        continue
                    S_tv, psi_tv, L_tv, M_S = _eval_kl_scores(
                        h_tv, mh_tv, g1_tv, g2_tv, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta
                    )
                    mu_psi = float(np.mean(psi_tv))
                    lqm_bias = 0.5 * float(np.mean(L_tv)) * prop_mse_tv
                    obs_diff = float(np.mean(S_tv)) - mu_psi
                    se_diff = float(np.std(S_tv - psi_tv, ddof=1)) / np.sqrt(max(len(S_tv), 1))
                    c_S_raw = mu_psi + (max(lqm_bias, obs_diff - 0.5 * se_diff) if obs_diff > 0.0 else lqm_bias)
                    b, c_S_s, c_Q, pe = _tune_coupled_bet_general(S_tv, c_S_raw, M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + t + eta * (B_kl - 1.0) + pe
                    if pred < best_pred:
                        best_pred, best_cfg = pred, (t, eta, b, c_S_s, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                t, eta, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce, _, _, _ = _eval_kl_scores(
                    h_cert, mh_ce, gY1_cert, gY2_cert, g_lo, g_hi, h_bounds, m_bounds_by_h, s, t, eta
                )
                if not (np.all(S_ce <= M_S + 1e-09 * max(1.0, M_S))):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-09 * max(1.0, M_S))')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + t + eta * (B_kl - 1.0) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
            else:
                raise ValueError(prior)
            endpoints[sname] = float(U_raw)

        results_by_alpha[alpha] = _checked_interval(endpoints, h_lo, h_hi)
    return results_by_alpha


def certify_archival_s1_coupled(
    prior: str,
    h_cert, gY_cert, gY_obs_cert, gsq_obs_cert,
    h_tr, gY_tr, gY_obs_tr, gsq_obs_tr,
    g_range, L_g, beta_g, B, eps1, eps2,
    transport_mode="w2", B_kl=None, w_lo=0.0, w_hi=1e6,
    alphas=(0.05,), h_bounds=(0.0, 1.0),
) -> dict:
    """Exact Archival k=1 (Channel J) coupled betting certifier via Jensen upper envelope."""
    transport_mode, alphas = _validate_protocol(locals())
    m, nQ = len(h_cert), len(gY_obs_cert)
    g_lo, g_hi = g_range
    h_lo, h_hi = h_bounds
    rms_g_tr = float(np.sqrt(max(float(np.mean(gsq_obs_tr)), 1e-10)))
    alpha_Q = eps2 / max(rms_g_tr, 1e-4) if (transport_mode == "w2" and eps2 > 0) else 0.0
    w_lo_e, w_hi_e = (0.0, np.inf) if prior == "chi2_nonneg" else (w_lo, w_hi)
    results = {}

    for alpha in alphas:
        delta = alpha / 2.0
        endpoints = {}
        for sname, s in (("upper", 1.0), ("lower", -1.0)):
            G_obs_tr, M_Gs, det_c = _build_obs_score(
                gY_obs_tr, gsq_obs_tr, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q
            )
            G_obs_ce, M_Gs_ce, _ = _build_obs_score(
                gY_obs_cert, gsq_obs_cert, g_range, L_g, beta_g, s, eps1, eps2, transport_mode, alpha_Q
            )
            if not (abs(M_Gs - M_Gs_ce) < 1e-12 and np.all(G_obs_ce <= M_Gs + 1e-10)):
                raise ValueError('invariant violated: abs(M_Gs - M_Gs_ce) < 1e-12 and np.all(G_obs_ce <= M_Gs + 1e-10)')
            R_tr, R_ce = s * (h_tr - gY_tr), s * (h_cert - gY_cert)
            R_min = (h_lo - g_hi) if s > 0 else (-h_hi + g_lo)
            R_max = (h_hi - g_lo) if s > 0 else (-h_lo + g_hi)

            if prior == "chi2_zeroslack":
                mu_tr = float(np.clip(np.mean(R_tr), R_min, R_max))
                H_R = max(R_max - mu_tr, mu_tr - R_min)
                best_p, best_cfg = np.inf, None
                for a in _quadratic_candidates(R_tr,R_tr,mu_tr,B,H_R,m,delta):
                    S_tr = R_tr + a * ((R_tr - mu_tr) ** 2)
                    M_S = R_max + a * (H_R ** 2)
                    b, c_S, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + (B * B) / (4.0 * a) + pe
                    if pred < best_p:
                        best_p, best_cfg = pred, (a, b, c_S, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                a, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce = R_ce + a * ((R_ce - mu_tr) ** 2)
                if not (np.all(S_ce <= M_S + 1e-10)):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-10)')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + (B * B) / (4.0 * a) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D

            elif prior in ("chi2_nonneg", "huber"):
                B_eff2 = huber_b_eff_sq(B, w_lo_e, w_hi_e)
                best_p, best_cfg = np.inf, None
                r_lo_tr, r_hi_tr = float(R_tr.min()), float(R_tr.max())
                for eta in np.geomspace(0.02, 5.0, 18):
                    eta = float(eta)
                    res_t = minimize_scalar(
                        lambda tt: tt + float(np.mean(huber_phi(R_tr - tt, eta, w_lo_e, w_hi_e))),
                        bounds=(r_lo_tr - 2.0 * eta - 0.5, r_hi_tr + 0.5), method="bounded",
                    )
                    t = float(res_t.x)
                    S_tr = huber_phi(R_tr - t, eta, w_lo_e, w_hi_e)
                    M_S = float(max(huber_phi(R_min - t, eta, w_lo_e, w_hi_e), huber_phi(R_max - t, eta, w_lo_e, w_hi_e)))
                    b, c_S, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + t + 0.5 * eta * (1.0 + B_eff2) + pe
                    if pred < best_p:
                        best_p, best_cfg = pred, (t, eta, b, c_S, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                t, eta, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce = huber_phi(R_ce - t, eta, w_lo_e, w_hi_e)
                if not (np.all(S_ce <= M_S + 1e-10)):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-10)')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + t + 0.5 * eta * (1.0 + B_eff2) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D

            elif prior == "kl":
                if not (B_kl is not None):
                    raise ValueError('invariant violated: B_kl is not None')
                rm = float(np.max(R_tr))
                best_p, best_cfg = np.inf, None
                for eta in np.geomspace(0.10, 8.0, 22):
                    eta = float(eta)
                    t = rm + eta * float(np.log(np.mean(np.exp((R_tr - rm) / eta))))
                    if (R_max - t) / eta > 10.0:
                        continue
                    S_tr = kl_psi(R_tr - t, eta)
                    M_S = float(kl_psi(R_max - t, eta))
                    b, c_S, c_Q, pe = _tune_coupled_bet_general(S_tr, float(np.mean(S_tr)), M_S, G_obs_tr, M_Gs, m, nQ, delta)
                    pred = det_c + t + eta * (B_kl - 1.0) + pe
                    if pred < best_p:
                        best_p, best_cfg = pred, (t, eta, b, c_S, c_Q, M_S)
                if best_cfg is None:
                    raise ArithmeticError("no finite betting candidate")
                t, eta, b, c_S, c_Q, M_S = best_cfg
                D = m * b
                S_ce = kl_psi(R_ce - t, eta)
                if not (np.all(S_ce <= M_S + 1e-09 * max(1.0, M_S))):
                    raise ValueError('invariant violated: np.all(S_ce <= M_S + 1e-09 * max(1.0, M_S))')
                fac_S = 1.0 + b * (c_S - S_ce)
                fac_Q = 1.0 + (D / nQ) * (c_Q - G_obs_ce)
                if not (np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q > 0.0)):
                    raise ValueError('invariant violated: np.isfinite(fac_S).all() and np.isfinite(fac_Q).all() and np.all(fac_S > 0.0) and np.all(fac_Q ')
                U_raw = det_c + t + eta * (B_kl - 1.0) + c_S + c_Q + (np.log(1.0 / delta) - float(np.sum(np.log(fac_S))) - float(np.sum(np.log(fac_Q)))) / D
            else:
                raise ValueError(prior)
            endpoints[sname] = float(U_raw)

        results[alpha] = _checked_interval(endpoints, h_lo, h_hi)
    return results


# ===========================================================================
# 4. 6D PairedMM-KL Global Positive-Weight Point Estimator (k=2)
# ===========================================================================
class DetectorBasis6D:
    """Rich 6D additive + key substructure tensor-product spline basis on
    [Mass, PT, Tau21, SoftDropMass, NConst, AbsEta].
    """
    def __init__(self, mu_y, sd_y, knots_list, inter_m, inter_t, inter_sd):
        self.mu_y = mu_y
        self.sd_y = sd_y
        self.knots_list = knots_list
        self.inter_m = inter_m
        self.inter_t = inter_t
        self.inter_sd = inter_sd
        self.dims_add = [len(k) for k in knots_list]
        self.n_mt = len(inter_m) * len(inter_t)
        self.n_msd = len(inter_m) * len(inter_sd)
        self.n_params = sum(self.dims_add) + self.n_mt + self.n_msd

    @classmethod
    def create(cls, Y_ref: np.ndarray):
        mu_y = np.mean(Y_ref, axis=0)
        sd_y = np.maximum(np.std(Y_ref, axis=0, ddof=1), 1e-6)
        Yw = (Y_ref - mu_y[None, :]) / sd_y[None, :]
        # Tail-resolved mass knots covering both QCD peak (~35-50 GeV) and W peak (~80 GeV)
        qm = np.quantile(Yw[:, 0], np.linspace(0.002, 0.998, 26))
        tm = np.linspace(np.quantile(Yw[:, 0], 0.78), np.quantile(Yw[:, 0], 0.999), 8)[1:-1]
        k0 = np.unique(np.concatenate([qm, tm]))
        k1 = np.unique(np.quantile(Yw[:, 1], np.linspace(0.005, 0.995, 10)))
        k2 = np.unique(np.quantile(Yw[:, 2], np.linspace(0.005, 0.995, 12)))
        k3 = np.unique(np.quantile(Yw[:, 3], np.linspace(0.005, 0.995, 14)))
        k4 = np.unique(np.quantile(Yw[:, 4], np.linspace(0.005, 0.995, 10)))
        k5 = np.unique(np.quantile(Yw[:, 5], np.linspace(0.005, 0.995, 6)))
        im = np.unique(np.quantile(Yw[:, 0], np.linspace(0.02, 0.98, 6)))
        it = np.unique(np.quantile(Yw[:, 2], np.linspace(0.05, 0.95, 4)))
        isd = np.unique(np.quantile(Yw[:, 3], np.linspace(0.05, 0.95, 4)))
        return cls(mu_y, sd_y, [k0, k1, k2, k3, k4, k5], im, it, isd)

    def design(self, Y: np.ndarray) -> np.ndarray:
        Yw = (Y - self.mu_y[None, :]) / self.sd_y[None, :]
        blocks = [_hat_1d(Yw[:, d], self.knots_list[d]) for d in range(6)]
        Im = _hat_1d(Yw[:, 0], self.inter_m)
        It = _hat_1d(Yw[:, 2], self.inter_t)
        Isd = _hat_1d(Yw[:, 3], self.inter_sd)
        P_mt = (Im[:, :, None] * It[:, None, :]).reshape(len(Y), self.n_mt)
        P_msd = (Im[:, :, None] * Isd[:, None, :]).reshape(len(Y), self.n_msd)
        return np.hstack(blocks + [P_mt, P_msd])

    def penalties(self):
        P = np.zeros((self.n_params, self.n_params), dtype=float)

        def _d2(ks):
            K = len(ks)
            D2 = np.zeros((K - 2, K), dtype=float)
            for j in range(K - 2):
                h1 = max(ks[j + 1] - ks[j], 1e-6)
                h2 = max(ks[j + 2] - ks[j + 1], 1e-6)
                hm = 0.5 * (h1 + h2)
                D2[j, j] = 1.0 / (h1 * hm)
                D2[j, j + 1] = -(1.0 / h1 + 1.0 / h2) / hm
                D2[j, j + 2] = 1.0 / (h2 * hm)
            return D2.T @ D2

        def _d1(ks):
            K = len(ks)
            D1 = np.zeros((K - 1, K), dtype=float)
            for j in range(K - 1):
                h = max(ks[j + 1] - ks[j], 1e-6)
                D1[j, j] = -1.0 / h
                D1[j, j + 1] = 1.0 / h
            return D1.T @ D1

        off = 0
        for d, ks in enumerate(self.knots_list):
            K = len(ks)
            P[off : off + K, off : off + K] = _d2(ks) + 0.05 * _d1(ks)
            off += K
        P[off:, off:] = 4.0 * np.eye(self.n_params - off)
        return P, np.eye(self.n_params)


def paired_mm_kl_weights_6d(
    X_sim: np.ndarray,
    Y1_sim: np.ndarray,
    Y2_sim: np.ndarray,
    Y_obs: np.ndarray,
    n_steps: int = 8,
):
    """6D PairedMM-KL strictly positive multiplicative weights w(X) > 0."""
    basis = DetectorBasis6D.create(Y1_sim)
    n, nQ = len(X_sim), len(Y_obs)
    Phi1 = basis.design(Y1_sim)
    Phi2 = basis.design(Y2_sim)
    Phi_bar = 0.5 * (Phi1 + Phi2)
    Phi_obs = basis.design(Y_obs)
    P_sm, P_id = basis.penalties()

    mu_x = X_sim.mean(0)
    sd_x = np.maximum(X_sim.std(0, ddof=1), 1e-6)
    Xs = (X_sim - mu_x) / sd_x

    qm = np.quantile(Xs[:, 0], np.linspace(0.002, 0.998, 24))
    tm = np.linspace(np.quantile(Xs[:, 0], 0.78), np.quantile(Xs[:, 0], 0.999), 8)[1:-1]
    km = np.unique(np.concatenate([qm, tm]))
    kt = np.unique(np.quantile(Xs[:, 2], np.linspace(0.005, 0.995, 10)))
    ksd = np.unique(np.quantile(Xs[:, 3], np.linspace(0.005, 0.995, 12)))
    kp = np.unique(np.quantile(Xs[:, 1], np.linspace(0.005, 0.995, 8)))
    kn = np.unique(np.quantile(Xs[:, 4], np.linspace(0.005, 0.995, 8)))
    im = np.unique(np.quantile(Xs[:, 0], np.linspace(0.05, 0.98, 6)))

    Sm = _hat_1d(Xs[:, 0], km)
    St = _hat_1d(Xs[:, 2], kt)
    Ssd = _hat_1d(Xs[:, 3], ksd)
    Sp = _hat_1d(Xs[:, 1], kp)
    Sn = _hat_1d(Xs[:, 4], kn)
    Im = _hat_1d(Xs[:, 0], im)
    Psi_all = np.hstack([
        np.ones((n, 1)), Sm, St, Ssd, Sp, Sn,
        Xs[:, 5:6], Xs[:, 5:6] ** 2,
        Im * Xs[:, 2:3], Im * Xs[:, 3:4],
    ])
    p_x = Psi_all.shape[1]

    def _d2(ks):
        K = len(ks)
        D2 = np.zeros((K - 2, K), dtype=float)
        for j in range(K - 2):
            h1, h2 = max(ks[j + 1] - ks[j], 1e-6), max(ks[j + 2] - ks[j + 1], 1e-6)
            hm = 0.5 * (h1 + h2)
            D2[j, j], D2[j, j + 1], D2[j, j + 2] = 1.0 / (h1 * hm), -(1.0 / h1 + 1.0 / h2) / hm, 1.0 / (h2 * hm)
        return D2.T @ D2

    Pen_x = np.zeros((p_x, p_x), dtype=float)
    off = 1
    for ks in (km, kt, ksd, kp, kn):
        K = len(ks)
        Pen_x[off : off + K, off : off + K] = 2e-4 * _d2(ks) + 1e-5 * np.eye(K)
        off += K
    Pen_x[off:, off:] = 2e-3 * np.eye(p_x - off)

    def _fit(idx_s, idx_q, vw, ls):
        P1, P2, Pb = Phi1[idx_s], Phi2[idx_s], Phi_bar[idx_s]
        Pq = Phi_obs[idx_q]
        Psi = Psi_all[idx_s]
        m_s = len(P1)
        G_x = (Psi.T @ Psi) / m_s + Pen_x
        L_x = np.linalg.cholesky(G_x + 1e-8 * np.eye(p_x))

        def project_x(vals):
            rhs_x = (Psi.T @ vals) / m_s
            beta = np.linalg.solve(L_x.T, np.linalg.solve(L_x, rhs_x))
            return Psi @ beta, beta

        D_diff = P1 - P2
        mu_q = Pq.mean(0)
        c = np.zeros(basis.n_params, dtype=float)
        w = np.ones(m_s, dtype=float)
        beta = np.zeros(p_x, dtype=float)
        for st in range(n_steps):
            wn = w / np.sum(w)
            mu_w = wn @ Pb
            grad = mu_w - mu_q + ls * (P_sm @ c) + 1e-6 * c
            G_var_w = 0.5 * ((D_diff * wn[:, None]).T @ D_diff)
            grad = grad + vw * (G_var_w @ c)
            A1, A2 = P1 - mu_w, P2 - mu_w
            H_c = 0.5 * ((A1 * wn[:, None]).T @ A2 + (A2 * wn[:, None]).T @ A1)
            ev, U = np.linalg.eigh(H_c)
            H_psd = (U * np.maximum(ev, 0.0)) @ U.T
            H_reg = H_psd + vw * G_var_w + ls * P_sm + 1e-5 * P_id
            step = np.linalg.solve(H_reg, grad)
            lr = 0.75 if st < 4 else 0.5
            c = c - lr * step
            z_raw, beta = project_x(Pb @ c)
            z_hat = np.clip(z_raw, -5.0, 5.0)
            z_hat -= np.max(z_hat)
            w = np.exp(z_hat)
            w /= np.mean(w)
        return c, w, beta

    n_fit, nQ_fit = int(0.75 * n), int(0.75 * nQ)
    Pq_v, Psi_v = Phi_obs[nQ_fit:], Psi_all[n_fit:]
    best_obj, best_hp = 0.0, None
    for vw in (0.01, 0.06, 0.25):
        for ls in (1e-4, 8e-4, 5e-3, 4e-2):
            c_f, _, beta_f = _fit(slice(0, n_fit), slice(0, nQ_fit), vw, ls)
            z_v = np.clip(Psi_v @ beta_f, -5.0, 5.0)
            zm = float(np.max(z_v))
            ez = np.exp(z_v - zm)
            log_mgf = zm + float(np.log(np.mean(ez)))
            gobs_v = Pq_v @ c_f
            var_pen = float(np.var(gobs_v, ddof=1) / len(gobs_v) + np.var(ez, ddof=1) / ((np.mean(ez) ** 2) * len(ez)))
            dual_val = float(np.mean(gobs_v)) - log_mgf - 2.0 * var_pen
            if dual_val > best_obj:
                best_obj, best_hp = dual_val, (vw, ls)

    if best_hp is None:
        w_full = np.ones(n, dtype=float)
        return w_full, {"hp": None, "ess_frac": 1.0, "w_max": 1.0}

    _, w_full, _ = _fit(slice(0, n), slice(0, nQ), best_hp[0], best_hp[1])
    ess_frac = float((np.sum(w_full) ** 2) / (n * np.sum(w_full ** 2)))
    return w_full, {"hp": best_hp, "ess_frac": ess_frac, "w_max": float(np.max(w_full))}


# ===========================================================================
# 5. Strong 6D PyTorch MLP OmniFold + Independent Cold-Start Data+MC Bootstrap
# ===========================================================================
def _fit_batched_mlp_clf(Z_t, y_t, SW_t, hidden=64, epochs=14, lr=5e-3, wd=1e-4, bs=4096, seed=0):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    K, N = SW_t.shape
    d = Z_t.shape[1]
    W1 = torch.empty(K, d, hidden).uniform_(-1.0 / np.sqrt(d), 1.0 / np.sqrt(d)).requires_grad_(True)
    b1 = torch.zeros(K, 1, hidden, requires_grad=True)
    W2 = torch.empty(K, hidden, hidden).uniform_(-1.0 / np.sqrt(hidden), 1.0 / np.sqrt(hidden)).requires_grad_(True)
    b2 = torch.zeros(K, 1, hidden, requires_grad=True)
    W3 = torch.empty(K, hidden, 1).uniform_(-1.0 / np.sqrt(hidden), 1.0 / np.sqrt(hidden)).requires_grad_(True)
    b3 = torch.zeros(K, 1, 1, requires_grad=True)
    opt = torch.optim.AdamW([W1, b1, W2, b2, W3, b3], lr=lr, weight_decay=wd)

    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            zb = Z_t[idx].unsqueeze(0).expand(K, -1, -1)
            yb = y_t[idx].unsqueeze(0).expand(K, -1)
            swb = SW_t[:, idx]
            h1 = F.silu(torch.bmm(zb, W1) + b1)
            h2 = F.silu(torch.bmm(h1, W2) + b2)
            logits = (torch.bmm(h2, W3) + b3).squeeze(-1)
            loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * swb).mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict_proba(Z_ev):
        out = []
        for i in range(0, len(Z_ev), 8192):
            zb = Z_ev[i : i + 8192].unsqueeze(0).expand(K, -1, -1)
            h1 = F.silu(torch.bmm(zb, W1) + b1)
            h2 = F.silu(torch.bmm(h1, W2) + b2)
            lg = (torch.bmm(h2, W3) + b3).squeeze(-1)
            out.append(torch.sigmoid(lg))
        return torch.cat(out, dim=1).numpy().astype(np.float64)

    return predict_proba


def run_omnifold_6d_mlp_bootstrap(
    Y_data: np.ndarray,
    X_sim: np.ndarray,
    Y_sim: np.ndarray,
    H_sim: np.ndarray,
    n_iter: int = 6,
    n_boot: int = 20,
    epochs: int = 14,
    chunk: int = 7,
    seed: int = 0,
    n_bins: int = 10,
) -> dict:
    """Full 6D PyTorch MLP OmniFold with independent cold-start Data+MC Poisson Bootstrap."""
    import torch

    rng = np.random.default_rng(seed)
    n_d, m_s = len(Y_data), len(Y_sim)
    K_tot = 1 + n_boot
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

    W_d_all = np.ones((K_tot, n_d), dtype=np.float64)
    W_s_all = np.ones((K_tot, m_s), dtype=np.float64)
    if n_boot > 0:
        W_d_all[1:] = rng.poisson(1.0, size=(n_boot, n_d)).astype(np.float64)
        W_s_all[1:] = rng.poisson(1.0, size=(n_boot, m_s)).astype(np.float64)
    W_d_all *= m_s / np.maximum(W_d_all.sum(axis=1, keepdims=True), 1e-8)
    W_s_all *= m_s / np.maximum(W_s_all.sum(axis=1, keepdims=True), 1e-8)

    W_fin = np.empty((K_tot, m_s), dtype=np.float64)
    for st in range(0, K_tot, chunk):
        en = min(K_tot, st + chunk)
        W_d, W_s = W_d_all[st:en], W_s_all[st:en]
        nu = np.ones((en - st, m_s), dtype=np.float64)
        for it in range(n_iter):
            mc_w = W_s * nu
            mc_w *= m_s / np.maximum(mc_w.sum(axis=1, keepdims=True), 1e-8)
            sw_y = torch.from_numpy(np.hstack([W_d, mc_w]).astype(np.float32))
            pred1 = _fit_batched_mlp_clf(Zy_t, yy_t, sw_y, epochs=epochs, seed=seed + 1000 * st + 17 * it)
            p1 = np.clip(pred1(Ys_t), 0.005, 0.995)
            omega = nu * (p1 / (1.0 - p1))

            om_w = W_s * omega
            om_w *= m_s / np.maximum(om_w.sum(axis=1, keepdims=True), 1e-8)
            sw_x = torch.from_numpy(np.hstack([om_w, W_s]).astype(np.float32))
            pred2 = _fit_batched_mlp_clf(Zx_t, yx_t, sw_x, epochs=epochs, seed=seed + 1000 * st + 17 * it + 5)
            p2 = np.clip(pred2(Xs_t), 0.005, 0.995)
            nu = p2 / (1.0 - p2)
            nu *= m_s / np.maximum((W_s * nu).sum(axis=1, keepdims=True), 1e-8)
            del pred1, pred2, sw_y, sw_x
        wf = W_s * nu
        wf /= np.maximum(wf.sum(axis=1, keepdims=True), 1e-12)
        W_fin[st:en] = wf
        gc.collect()

    all_est = W_fin @ H_sim
    pt = all_est[0]
    boots = all_est[1:]
    se = np.std(boots, axis=0, ddof=1)
    t_pw = float(sp_t.ppf(0.975, df=max(n_boot - 1, 1)))
    lo_pw = pt - t_pw * se
    hi_pw = pt + t_pw * se

    z_all = np.abs(boots[:, :n_bins] - boots[:, :n_bins].mean(0)) / np.maximum(se[:n_bins], 1e-8)
    q_maxt = float(np.quantile(np.max(z_all, axis=1), 0.95))
    t_sim = max(q_maxt, float(sp_t.ppf(1.0 - 0.05 / (2.0 * n_bins), df=max(n_boot - 1, 1))))
    lo_sim = pt[:n_bins] - t_sim * se[:n_bins]
    hi_sim = pt[:n_bins] + t_sim * se[:n_bins]
    return {
        "pt": pt, "se": se,
        "lo_pw": lo_pw, "hi_pw": hi_pw,
        "lo_sim": lo_sim, "hi_sim": hi_sim,
        "w0": W_fin[0],
    }


def run_ibu_1d_bootstrap(Y_data, X_sim, Y_sim, bin_edges, n_iter=4, n_boot=100, seed=0):
    rng = np.random.default_rng(seed)
    n_d, m_s = len(Y_data), len(Y_sim)
    n_bins = len(bin_edges) - 1
    y_edges = bin_edges.copy()
    bx_s = np.clip(np.digitize(X_sim[:, 0], bin_edges) - 1, 0, n_bins - 1)
    by_s = np.clip(np.digitize(Y_sim[:, 0], y_edges) - 1, 0, n_bins - 1)
    by_d = np.clip(np.digitize(Y_data[:, 0], y_edges) - 1, 0, n_bins - 1)

    def _ibu(wd, ws):
        qy = np.bincount(by_d, weights=wd, minlength=n_bins).astype(float)
        qy /= max(qy.sum(), 1e-12)
        R = np.zeros((n_bins, n_bins), dtype=float)
        np.add.at(R, (by_s, bx_s), ws)
        p0 = R.sum(axis=0)
        R_cond = R / np.maximum(p0[None, :], 1e-12)
        p = p0 / max(p0.sum(), 1e-12)
        for _ in range(n_iter):
            denom = np.maximum(R_cond @ p, 1e-12)
            p = p * (R_cond.T @ (qy / denom))
            p /= max(p.sum(), 1e-12)
        return p

    pt10 = _ibu(np.ones(n_d), np.ones(m_s))
    boots = np.empty((n_boot, n_bins), dtype=float)
    for b in range(n_boot):
        boots[b] = _ibu(rng.poisson(1.0, size=n_d).astype(float), rng.poisson(1.0, size=m_s).astype(float))
    se10 = np.std(boots, axis=0, ddof=1)
    z_all = np.abs(boots - boots.mean(0)) / np.maximum(se10, 1e-8)
    q_sim = max(float(np.quantile(np.max(z_all, axis=1), 0.95)), 2.807)
    return {
        "pt10": pt10, "se10": se10,
        "lo_pw10": np.clip(pt10 - 1.96 * se10, 0.0, 1.0),
        "hi_pw10": np.clip(pt10 + 1.96 * se10, 0.0, 1.0),
        "lo_sim10": np.clip(pt10 - q_sim * se10, 0.0, 1.0),
        "hi_sim10": np.clip(pt10 + q_sim * se10, 0.0, 1.0),
    }


def w1_binned(p_hat: np.ndarray, p_true: np.ndarray, edges: np.ndarray) -> float:
    centers = 0.5 * (edges[:-1] + edges[1:])
    ph = np.maximum(p_hat, 0.0)
    pt = np.maximum(p_true, 0.0)
    ph = ph / max(float(ph.sum()), 1e-12)
    pt = pt / max(float(pt.sum()), 1e-12)
    return float(wasserstein_distance(centers, centers, ph, pt))


def estimate_empirical_6d_divergence(X_nom: np.ndarray, X_obs: np.ndarray, seed: int = 0) -> dict:
    """Honest out-of-sample 6D truth divergence (B_chi2, B_kl) via 50/50 split PyTorch MLP classifier."""
    import torch

    rng = np.random.default_rng(seed)
    n0, n1 = len(X_nom), len(X_obs)
    p0, p1 = rng.permutation(n0), rng.permutation(n1)
    h0, h1 = n0 // 2, n1 // 2
    X0_tr, X0_te = X_nom[p0[:h0]], X_nom[p0[h0:]]
    X1_tr, X1_te = X_obs[p1[:h1]], X_obs[p1[h1:]]

    mu = X0_tr.mean(0)
    sd = np.maximum(X0_tr.std(0), 1e-6)
    Z_tr = torch.from_numpy(np.vstack([(X1_tr - mu) / sd, (X0_tr - mu) / sd]).astype(np.float32))
    y_tr = torch.from_numpy(np.concatenate([np.ones(len(X1_tr), np.float32), np.zeros(len(X0_tr), np.float32)]))
    w1 = np.full(len(X1_tr), len(X0_tr) / len(X1_tr), dtype=np.float32)
    w0 = np.ones(len(X0_tr), dtype=np.float32)
    sw = torch.from_numpy(np.concatenate([w1, w0])[None, :])

    clf = _fit_batched_mlp_clf(Z_tr, y_tr, sw, hidden=64, epochs=18, lr=3e-3, wd=3e-4, bs=2048, seed=seed)
    p_x0 = np.clip(clf(torch.from_numpy(((X0_te - mu) / sd).astype(np.float32)))[0], 0.005, 0.995)
    p_x1 = np.clip(clf(torch.from_numpy(((X1_te - mu) / sd).astype(np.float32)))[0], 0.005, 0.995)
    r0 = p_x0 / (1.0 - p_x0)
    r0 = r0 / np.mean(r0)
    r1 = p_x1 / (1.0 - p_x1)
    r1 = r1 / np.mean(p_x0 / (1.0 - p_x0))

    chi2 = float(np.mean((r0 - 1.0) ** 2))
    kl = float(max(0.0, np.mean(np.log(np.maximum(r1, 1e-8)))))
    return {
        "B_chi2_6d": float(np.sqrt(max(chi2, 0.0))),
        "B_kl_6d": kl,
        "w_q99": float(np.quantile(r0, 0.99)),
        "w_max": float(np.max(r0)),
    }
