"""Merge sharded .npz files into final clean production datasets and run physics/integrity audit."""
import glob
import os
import sys
import numpy as np


def load_checked(path, names, seen):
    with np.load(path,allow_pickle=False) as source:
        d = dict(source)
    n = len(d["X"])
    if n < 1 or n != int(d["n_kept"]) or int(d["n_raw"]) < n:
        raise ValueError("invalid shard counts: "+path)
    for k in ("X",)+names:
        if d[k].shape != (n,6) or not np.isfinite(d[k]).all():
            raise ValueError("bad or unaligned array: "+path)
    import hashlib
    digest = hashlib.sha256(d["X"].tobytes()).digest()
    if digest in seen:
        raise ValueError("duplicate truth shard: "+path)
    seen.add(digest)
    if "max_gen_diff" in d and not 0 <= float(d["max_gen_diff"]) < 1e-4:
        raise ValueError("invalid truth agreement: "+path)
    return d


def merge_pair(pattern, out_path, crn_pattern=None, crn_out=None):
    files = sorted(glob.glob(pattern))
    if not (len(files) > 0):
        raise ValueError(f'No files matched {pattern}')
    Xs, Y1s, Y2s = [], [], []
    n_raw_tot, max_diff = 0, 0.0
    seen = set()
    for f in files:
        d = load_checked(f, ("Y1","Y2"), seen)
        Xs.append(d["X"])
        Y1s.append(d["Y1"])
        Y2s.append(d["Y2"])
        n_raw_tot += int(d["n_raw"])
        max_diff = max(max_diff, float(d["max_gen_diff"]))
    X = np.concatenate(Xs, axis=0)
    Y1 = np.concatenate(Y1s, axis=0)
    Y2 = np.concatenate(Y2s, axis=0)
    if not (max_diff < 0.0001):
        raise ValueError(f'FATAL max|X1-X2|={max_diff}')
    np.savez_compressed(out_path, X=X, Y1=Y1, Y2=Y2, n_raw=np.int64(n_raw_tot), max_gen_diff=np.float64(max_diff))
    print(
        f"[MERGED PAIR] {out_path}: N={len(X)}/{n_raw_tot} ({len(X)/n_raw_tot*100:.2f}%), "
        f"max|X1-X2|={max_diff:.2e}, m_gen={X[:,0].mean():.2f}, m_d1={Y1[:,0].mean():.2f}, "
        f"m_d2={Y2[:,0].mean():.2f}, std(d1-d2)={np.std(Y1[:,0]-Y2[:,0]):.2f} GeV"
    )

    if crn_pattern and crn_out:
        cfiles = sorted(glob.glob(crn_pattern))
        if not (len(cfiles) > 0):
            raise ValueError(f'No CRN files matched {crn_pattern}')
        cX, cY1, cYj = [], [], []
        crn_seen = set()
        for f in cfiles:
            d = load_checked(f, ("Y1","Y1_jes"), crn_seen)
            if "Y1_jes" in d:
                cX.append(d["X"])
                cY1.append(d["Y1"])
                cYj.append(d["Y1_jes"])
        cX = np.concatenate(cX, axis=0)
        cY1 = np.concatenate(cY1, axis=0)
        cYj = np.concatenate(cYj, axis=0)
        np.savez_compressed(crn_out, X=cX, Y1=cY1, Y1_jes=cYj)
        # Measure CRN shift in whitened metric (whitened by nominal Y1 std)
        sd_y = np.maximum(np.std(Y1, axis=0), 1e-6)
        diff_w = (cYj - cY1) / sd_y
        norms_w = np.linalg.norm(diff_w, axis=1)
        eps1_6d = float(np.mean(norms_w))
        eps2_6d = float(np.sqrt(np.mean(norms_w ** 2)))
        print(
            f"[MERGED CRN ] {crn_out}: N={len(cX)}, mean(m_jes-m1)={np.mean(cYj[:,0]-cY1[:,0]):+.3f} GeV, "
            f"mean(pT_jes/pT1)={np.mean(cYj[:,1]/np.maximum(cY1[:,1],1)):.5f}, "
            f"6D whitened CRN eps1={eps1_6d:.5f}, eps2={eps2_6d:.5f}"
        )


def merge_single(pattern, out_path):
    files = sorted(glob.glob(pattern))
    if not (len(files) > 0):
        raise ValueError(f'No files matched {pattern}')
    Xs, Ys = [], []
    n_raw_tot = 0
    seen = set()
    for f in files:
        d = load_checked(f, ("Y",), seen)
        Xs.append(d["X"])
        Ys.append(d["Y"])
        n_raw_tot += int(d["n_raw"])
    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    np.savez_compressed(out_path, X=X, Y=Y, n_raw=np.int64(n_raw_tot))
    print(
        f"[MERGED OBS ] {out_path:38s}: N={len(X):5d}/{n_raw_tot:5d} ({len(X)/n_raw_tot*100:.2f}%), "
        f"m_gen={X[:,0].mean():5.2f}, m_rec={Y[:,0].mean():5.2f}, pT_gen={X[:,1].mean():5.1f}, "
        f"tau21={X[:,2].mean():.3f}, mSD={X[:,3].mean():5.2f}, N={X[:,4].mean():4.1f}"
    )


def main():
    expected = {"nom":24,"obs_closure":10,"obs_a14_nom":10,"obs_a14_jes":10,
                "obs_zw":4,"obs_hw_nom":16,"obs_hw_jes":16}
    for label, n in expected.items():
        names = sorted(glob.glob(f"prod_shards/{label}_*.npz"))
        if names != [f"prod_shards/{label}_{i:02d}.npz" for i in range(n)]:
            raise ValueError("incomplete or unexpected shard set "+label)
    os.makedirs("prod_data", exist_ok=True)
    merge_pair(
        "prod_shards/nom_*.npz",
        "prod_data/nom_monash_k2.npz",
        crn_pattern="prod_shards/nom_0[0-5].npz",
        crn_out="prod_data/nom_monash_crn_jes25.npz",
    )
    merge_single("prod_shards/obs_closure_*.npz", "prod_data/obs_closure_monash.npz")
    merge_single("prod_shards/obs_a14_nom_*.npz", "prod_data/obs_a14.npz")
    merge_single("prod_shards/obs_a14_jes_*.npz", "prod_data/obs_a14_jes25.npz")
    merge_single("prod_shards/obs_zw_*.npz", "prod_data/obs_zw_signal.npz")
    merge_single("prod_shards/obs_hw_nom_*.npz", "prod_data/obs_herwig7.npz")
    merge_single("prod_shards/obs_hw_jes_*.npz", "prod_data/obs_herwig7_jes25.npz")
    print("\nALL PRODUCTION DATASETS MERGED AND VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
