"""Extract clean 6D particle-level (X) and detector-level (Y) leading anti-kT R=0.8 jet observables
from real C++ Delphes 3.5.1 ROOT files into compact float32 .npz shards.

6D Observable Vector (identical definition for GenJet X and Reco Jet Y):
  0: Mass          [GeV]   - leading jet invariant mass m
  1: PT            [GeV]   - leading jet transverse momentum pT
  2: Tau21         [0, 1]  - 2-prong N-subjettiness ratio tau_2 / max(tau_1, 1e-6)
  3: SoftDropMass  [GeV]   - SoftDrop groomed mass (beta=0, z_cut=0.1)
  4: NConst        [count] - total constituent multiplicity (NCharged + NNeutrals)
  5: AbsEta        [|eta|] - leading jet absolute pseudorapidity

Usage:
  # Paired k=2 nominal shard (optionally with matched-seed CRN JES+2.5% file):
  python3 extract_k2_shard.py pair out.npz d1.root d2.root [jes.root]
  # Single observed shard:
  python3 extract_k2_shard.py single out.npz obs.root
"""
import sys
import numpy as np


def _extract_6d_from_tree(root_path: str):
    import uproot

    t = uproot.open(root_path)["Delphes"]

    def read_branch(prefix):
        pt = t[f"{prefix}/{prefix}.PT"].array(library="np")
        mass = t[f"{prefix}/{prefix}.Mass"].array(library="np")
        eta = t[f"{prefix}/{prefix}.Eta"].array(library="np")
        phi = t[f"{prefix}/{prefix}.Phi"].array(library="np")
        tau = t[f"{prefix}/{prefix}.Tau[5]"].array(library="np")
        nch = t[f"{prefix}/{prefix}.NCharged"].array(library="np")
        nneu = t[f"{prefix}/{prefix}.NNeutrals"].array(library="np")
        sd = t[f"{prefix}/{prefix}.SoftDroppedP4[5]"].array(library="np")

        n_ev = len(pt)
        has_jet = np.zeros(n_ev, dtype=bool)
        feats = np.zeros((n_ev, 6), dtype=np.float32)
        eta_signed = np.zeros(n_ev, dtype=np.float32)
        phi_arr = np.zeros(n_ev, dtype=np.float32)

        for i in range(n_ev):
            if len(pt[i]) == 0:
                continue
            has_jet[i] = True
            t1 = float(tau[i][0][0])
            t2 = float(tau[i][0][1])
            tau21 = float(np.clip(t2 / max(t1, 1e-6), 0.0, 1.5))

            # SoftDroppedP4[5]: index 0 is the groomed jet 4-vector (uproot TLorentzVector)
            p4 = sd[i][0][0]
            fp = p4.member("fP")
            e_sd = float(p4.member("fE"))
            px_sd = float(fp.member("fX"))
            py_sd = float(fp.member("fY"))
            pz_sd = float(fp.member("fZ"))
            m2_sd = e_sd * e_sd - (px_sd * px_sd + py_sd * py_sd + pz_sd * pz_sd)
            m_sd = float(np.sqrt(max(m2_sd, 0.0)))

            feats[i, 0] = max(float(mass[i][0]), 0.0)
            feats[i, 1] = float(pt[i][0])
            feats[i, 2] = tau21
            feats[i, 3] = m_sd
            feats[i, 4] = float(nch[i][0]) + float(nneu[i][0])
            feats[i, 5] = abs(float(eta[i][0]))
            eta_signed[i] = float(eta[i][0])
            phi_arr[i] = float(phi[i][0])
        return has_jet, feats, eta_signed, phi_arr

    has_g, X, g_eta, g_phi = read_branch("GenJet")
    has_j, Y, j_eta, j_phi = read_branch("Jet")
    return has_g, X, has_j, Y, g_eta, g_phi, j_eta, j_phi


def main():
    mode = sys.argv[1]
    out_npz = sys.argv[2]

    if mode == "pair":
        d1_path = sys.argv[3]
        d2_path = sys.argv[4]
        jes_path = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "NONE" else None

        hg1, X1, hj1, Y1, ge1, gp1, je1, jp1 = _extract_6d_from_tree(d1_path)
        hg2, X2, hj2, Y2, _, _, _, _ = _extract_6d_from_tree(d2_path)
        assert len(X1) == len(X2), f"Length mismatch: {len(X1)} vs {len(X2)}"

        mask = hg1 & hg2 & hj1 & hj2
        if jes_path is not None:
            hgj, Xj, hjj, Yj, _, _, _, _ = _extract_6d_from_tree(jes_path)
            assert len(Xj) == len(X1), f"JES length mismatch: {len(Xj)} vs {len(X1)}"
            mask = mask & hgj & hjj

        # Hard sanity check: GenJet truth MUST be bit-identical between Draw 1 and Draw 2
        max_gen_diff = float(np.max(np.abs(X1[mask] - X2[mask])))
        assert max_gen_diff < 1e-4, f"FATAL: GenJet truth mismatch between d1 and d2: {max_gen_diff}"

        save_dict = {
            "X": X1[mask],
            "Y1": Y1[mask],
            "Y2": Y2[mask],
            "n_raw": np.int64(len(X1)),
            "n_kept": np.int64(np.sum(mask)),
            "max_gen_diff": np.float64(max_gen_diff),
        }
        if jes_path is not None:
            save_dict["Y1_jes"] = Yj[mask]
        np.savez_compressed(out_npz, **save_dict)
        print(
            f"[PAIR] {out_npz}: kept={int(np.sum(mask))}/{len(X1)} "
            f"(ret={np.mean(mask)*100:.2f}%), max|X1-X2|={max_gen_diff:.2e}, "
            f"m_gen={X1[mask,0].mean():.2f}, m_d1={Y1[mask,0].mean():.2f}, "
            f"std(d1-d2)={np.std(Y1[mask,0]-Y2[mask,0]):.2f}"
        )

    elif mode == "single":
        obs_path = sys.argv[3]
        hg, X, hj, Y, _, _, _, _ = _extract_6d_from_tree(obs_path)
        mask = hg & hj
        np.savez_compressed(
            out_npz,
            X=X[mask],
            Y=Y[mask],
            n_raw=np.int64(len(X)),
            n_kept=np.int64(np.sum(mask)),
        )
        print(
            f"[SINGLE] {out_npz}: kept={int(np.sum(mask))}/{len(X)} "
            f"(ret={np.mean(mask)*100:.2f}%), m_gen={X[mask,0].mean():.2f}, "
            f"m_reco={Y[mask,0].mean():.2f}, tau21_gen={X[mask,2].mean():.3f}, "
            f"mSD_gen={X[mask,3].mean():.2f}, N_gen={X[mask,4].mean():.1f}"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
