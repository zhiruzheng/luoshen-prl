"""Fixed-quota sensitivity check for simulated mixture data.

The stratum labels are known from the pseudo-data design. No labels, truths or
nuisance fits may be inferred from the evaluation outcomes for this procedure.
All other constants are frozen before the corresponding evaluation draws.
"""
import math
import numpy as np


def fixed_weights(labels, fraction):
    """A weight vector summing to one, or fail if positive strata are missing."""
    z = np.asarray(labels)
    if z.ndim != 1 or z.size == 0 or not np.isin(z, [0, 1]).all():
        raise ValueError("expected nonempty binary design labels")
    if not (0 < fraction < 1):
        raise ValueError("a mixture requires both components")
    yes = z.astype(bool)
    n = int(yes.sum())
    if n == 0 or n == len(yes):
        raise ValueError("cannot estimate an absent stratum")
    return np.where(yes, fraction / n, (1.0 - fraction) / (len(yes) - n))


def fixed_endpoint(S, G, *, weights, D, c_s, c_q, cap_s, cap_q, constant, delta, safety=.95):
    """One signed, unclipped endpoint with positive coupled factors.

    Rates are a function of the design counts and training constants alone.
    The identity kept here also gives the exact finite-sample width components.
    """
    S, G, w = [np.asarray(x, dtype=float) for x in (S, G, weights)]
    if (S.ndim != 1 or G.ndim != 1 or not S.size or not G.size or w.shape != G.shape
            or not all(np.isfinite(x).all() for x in (S, G, w))
            or not np.all(w > 0) or abs(float(w.sum()) - 1) > 2e-12):
        raise ValueError("invalid observations or design weights")
    if not all(math.isfinite(x) for x in [D, c_s, c_q, cap_s, cap_q, constant, delta, safety]):
        raise ValueError("nonfinite choice")
    if not (D > 0 and c_s < cap_s and c_q < cap_q and 0 < delta < 1 and 0 < safety < 1):
        raise ValueError("invalid frozen parameters")
    if S.max() > cap_s + 1e-10 or G.max() > cap_q + 1e-10:
        raise ValueError("score exceeds its prespecified bound")
    dose = min(D, safety * len(S) / (cap_s - c_s), safety / ((cap_q - c_q) * w.max()))
    u = dose / len(S) * (c_s - S)
    v = dose * w * (c_q - G)
    if min(u.min(), v.min()) <= -1:
        raise ArithmeticError("nonpositive factor")
    ls, lq = np.log1p(u), np.log1p(v)
    ms = float(S.mean())
    mg = float(np.sum(w * G))
    pen = math.log(1.0 / delta) / dose
    bend_s = float((u-ls).sum()) / dose
    bend_q = float((v-lq).sum()) / dose
    endpoint = constant + c_s + c_q + pen - (ls.sum() + lq.sum()) / dose
    alt = constant + ms + mg + pen + bend_s + bend_q
    if not math.isclose(endpoint, alt, rel_tol=1e-10, abs_tol=1e-11):
        raise ArithmeticError("logarithmic and additive forms disagree")
    return dict(value=float(endpoint), D=float(dose), mean_s=ms, mean_g=mg,
                constant=constant, log_penalty=pen, bend_s=bend_s, bend_q=bend_q,
                min_factor=float(1.0 + min(u.min(), v.min())),
                capped=int(dose < D * (1 - 1e-12)))
