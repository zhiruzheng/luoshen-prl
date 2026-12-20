"""Protocol utilities. Checks on archived rows cannot prove physical independence."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta


def require(test, message):
    if not test:
        raise ValueError(message)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as out:
        out.write(text)
    os.replace(out.name, path)


def fold_resample(w_plus, w_minus, rng, per_class=5000):
    """Split physical row indices before any weighted resampling, separately normalize."""
    w = np.asarray([w_plus, w_minus], dtype=float)
    require(w.ndim == 2 and w.shape[1] >= 4 and np.isfinite(w).all()
            and (w >= 0).all() and per_class > 0, "invalid witness weights")
    halves = np.array_split(rng.permutation(w.shape[1]), 2)
    draws = []
    for ids in halves:
        mass = w[:, ids].sum(axis=1)
        require((mass > 0).all(), "tilt has zero mass in a fold")
        draws.append(tuple(rng.choice(ids, per_class, replace=True, p=row[ids]/s)
                           for row, s in zip(w, mass)))
    require(not np.intersect1d(np.concatenate(draws[0]), np.concatenate(draws[1])).size,
            "audit row shared across AUC training and testing")
    return draws


def bounded_mean_ucb(x, delta):
    """One-sided upper bound for an iid mean in [0,1].

    For each fixed null mean m<1, E prod_i(1-c+c*(1-X_i)/(1-m))=1.
    A fixed mixture over c inherits this expectation. Its value increases in
    m, so the upper bracket of its 1/delta crossing is conservative.
    """
    x = np.asarray(x, dtype=float)
    require(0 < delta < 1 and x.ndim == 1 and x.size and np.isfinite(x).all()
            and x.min() >= 0 and x.max() <= 1, "invalid bounded observations or alpha")
    c = np.array([0.05, 0.2, 0.5, 0.8, 0.95])[:, None]
    lo, hi = 0., 1.
    for _ in range(42):
        m = (lo+hi)/2
        logs = np.log1p(c*((m-x)/(1-m))).sum(axis=1)
        if logsumexp(logs) - np.log(len(c)) >= -np.log(delta):
            hi = m
        else:
            lo = m
    return hi


def calibrate_crn(y, h, yj, hj, scale, B, cap, delta=0.01):
    """Frozen scale and cap, matched iid calibration pairs under P0.

    On good pairs use the squared standardized cost D. On every flip or
    exceedance, set D to zero and pay the entire oscillation of g times
    a transferred upper probability. No unverified global distance cap.
    """
    y, yj, scale = (np.asarray(v, dtype=float) for v in (y, yj, scale))
    h, hj = np.asarray(h), np.asarray(hj)
    require(y.shape == yj.shape and y.ndim == 2 and len(y) >= 2
            and scale.shape == (y.shape[1],) and h.shape == hj.shape == (len(y),)
            and h.dtype == hj.dtype == np.bool_, "invalid CRN dimensions")
    require(all(np.isfinite(x).all() for x in [y,yj,scale,np.asarray([B,cap,delta])])
            and (scale > 0).all() and cap > 0 and B >= 0 and 0 < delta < 1,
            "invalid CRN inputs")
    both, flip = h & hj, h ^ hj
    d = np.zeros(len(y))
    d[both] = np.square((yj[both]-y[both])/scale).sum(axis=1)
    require(np.isfinite(d).all(), "distance overflow")
    bad = flip | (d > cap)
    cost = np.where(bad, 0., d)
    # E_P cost <= E_0 cost + B sqrt(E_0 cost^2). No Gaussian lower bound.
    mu_hi = cap * bounded_mean_ucb(cost/cap, delta/3)
    second_hi = cap**2 * bounded_mean_ucb((cost/cap)**2, delta/3)
    n, k = len(y), int(bad.sum())
    p0 = 1. if k == n else float(beta.isf(delta/3, k+1, n-k))
    # p+B sqrt(p) is increasing throughout [0,1].
    p_hi = min(1., p0+B*np.sqrt(p0))
    return dict(eps2=float(np.sqrt(min(cap, mu_hi+B*np.sqrt(second_hi)))),
                eps2_plugin=float(np.sqrt(d.mean()+B*d.std(ddof=1))),
                exception_hi=float(p_hi), flip_rate=float(flip.mean()),
                n_exceed=int((d > cap).sum()), n_cal=n, alpha_crn=delta, cap=cap)


def validate_cache(d, paired, label, strict=False):
    n = len(d["X"])
    require(0 < n == int(d["n_fid"]) <= int(d["n_raw"]), label+" invalid row counts")
    for col, width in [("X",6), ("micro",8)]:
        require(d[col].shape == (n,width) and np.isfinite(d[col]).all(), label+" "+col)
    for view in ("c", "p"):
        for mu in (0,40,140,200):
            suffix = (["2"] if mu == 0 else ["ind","fpu","fhs"]) if paired else []
            for name in ["1","j"] + suffix:
                k = f"{view}{mu}_{name}"
                require(d[k].shape == (n,6) and np.isfinite(d[k]).all()
                        and d[k+"_has"].shape == (n,) and d[k+"_has"].dtype == np.bool_,
                        label+" invalid "+k)
    require(len(np.unique(np.column_stack([d["X"],d["micro"]]),axis=0)) == n,
            label+" repeated truth descriptor, investigate provenance")
    if "row_id" in d:
        require(d["row_id"].shape == (n,) and len(np.unique(d["row_id"])) == n,
                label+" duplicate shard/row ID")
    else:
        require(not strict, label+" missing row IDs")
    if "base_seed" in d:
        require(d["base_seed"].shape == (n,) and d["ev_id"].shape == (n,)
                and len(np.unique(np.stack([d["base_seed"],d["ev_id"]],axis=1),axis=0)) == n,
                label+" repeated generator stream key")
    return d


def cache_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def load_cache(path, paired):
    with np.load(path, allow_pickle=False) as data:
        return validate_cache(dict(data), paired, str(path))


def audit_pools(pools):
    seen, seeds = set(), set()
    for name, d in pools.items():
        truth = np.ascontiguousarray(np.column_stack([d["X"], d["micro"]]), dtype="<f4")
        rows = {row.tobytes() for row in truth}
        require(len(rows) == len(truth) and seen.isdisjoint(rows), "overlapping truth descriptors in "+name)
        seen.update(rows)
        if "base_seed" in d:
            ids = set(zip(d["base_seed"].tolist(),d["ev_id"].tolist()))
            require(not seeds.intersection(ids), "repeated shower key in "+name)
            seeds.update(ids)
    return {"descriptor_overlap": 0, "event_identity_verified": False,
            "shower_independence_verified": False,
            "row_ids_available": all("row_id" in v for v in pools.values()),
            "seed_keys_available": all("base_seed" in v for v in pools.values())}


def validate_shard(obj, index, spec, stamp):
    require(obj["idx"] == index and obj["kind"] == spec[0] and obj["spec"] == list(spec)
            and obj["stamp"] == stamp, f"wrong or stale shard {index}")
    row = obj["data"]
    if spec[0] == "b4b":
        require(row["key"] == f"{spec[1]}_mu{spec[2]}", "R5 key mismatch")
    else:
        require([row["det"], row["mu"]] == list(spec[1:3]), "wrong detector or pileup")
    if spec[0] == "b3":
        require([row["t_start"], row["t_end"]] == list(spec[3:]), "wrong trial range")
    json.dumps(row, allow_nan=False)


def validate_chunks(chunks):
    cursor = 0
    for ch in chunks:
        require(ch["t_start"] == cursor < ch["t_end"] <= 100
                and ch["n_pool"] == chunks[0]["n_pool"] >= 24000,
                "overlap, hole or pool mismatch in trial chunks")
        cursor = ch["t_end"]
    require(cursor == 100, "missing trials")


def validate_record(src, ch, exclusion):
    n = ch["t_end"] - ch["t_start"]
    w = np.asarray(src["w"])
    require(w.shape == (n,) and np.isfinite(w).all() and (w > 0).all(), "bad width vector")
    for k in ("cov","excl_1s","excl_2s"):
        require(type(src[k]) is int and 0 <= src[k] <= n, "invalid count")
    if exclusion:
        data = np.asarray(src["paired"], float)
        # trial, lower 1s minus reference, lower 2s, upper 2s, reference, mixture truth
        require(data.shape == (n,6) and np.isfinite(data).all(), "invalid margin record")
        tr, margin, lo, hi, ref, truth = data.T
        require(np.array_equal(tr, np.arange(ch["t_start"], ch["t_end"]))
                and np.allclose(hi-lo,w,rtol=1e-10,atol=1e-10)
                and np.sum(margin>0) == src["excl_1s"]
                and np.sum((ref<lo)|(ref>hi)) == src["excl_2s"]
                and np.sum((truth>=lo)&(truth<=hi)) == src["cov"], "inconsistent R4 decisions")

def witness_alignment(h, g1, g2, wp1, wm1, wp2, wm2):
    """Self-normalized plug-in diagnostics for a single fixed h,g and tilt.

    Each outcome is scored with the weight from the OTHER replica.
    No inference from an AUC, and no truncation of a noisy alignment to [0,1].
    """
    h,g1,g2,wp1,wm1,wp2,wm2 = map(lambda x:np.asarray(x,float),(h,g1,g2,wp1,wm1,wp2,wm2))
    require(h.ndim==1 and len(h)>1 and all(
        x.shape==h.shape and np.isfinite(x).all() for x in (h,g1,g2,wp1,wm1,wp2,wm2)),
        "invalid alignment rows")
    def norm(w):
        require(w.min()>=0 and w.mean()>0,"invalid witness weights")
        return w/w.mean()
    u1,u2=norm(wp1)-norm(wm1),norm(wp2)-norm(wm2)
    r1,r2=h-g1,h-g2
    dh=float(np.mean(u1*h))
    dg=float(np.mean(u1*g2))
    residual=float(np.mean(u1*r2))
    require(np.isclose(dh-dg,residual), "witness accounting failed")
    u2cross=float(np.mean(u1*u2))
    var=float(np.cov(r1,r2,ddof=1)[0,1])
    return dict(delta_h=dh,delta_g=dg,unresolved=residual,
                swapped_unresolved=float(np.mean(u2*r1)),norm_u_squared=u2cross,
                paired_var_r=var,alignment_squared=(residual**2/(u2cross*var)
                    if u2cross>0 and var>0 else None))
