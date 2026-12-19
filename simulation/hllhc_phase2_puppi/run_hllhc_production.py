import os, sys, re, time, json, shutil, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parents[2])))
HDIR = BASE / "hllhc_pu"
CARDS = HDIR / "cards"
HEPMC_DIR = HDIR / "hepmc_shared"
SHARDS_DIR = HDIR / "prod_shards"
OUT_DIR = HDIR / "prod_data"

MUS = [0, 60, 140, 200]
N_WORKERS = 32  # Safe (<50% of 72-core node)

# 1. Build self-contained CMS Phase-II PUPPI cards (fast PUPPI + zero-cost CRN JES+2.5%, plus withraw ref)
def build_cards():
    for d in (CARDS, HEPMC_DIR, SHARDS_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    DREAL = Path("/cvmfs/sft.cern.ch/lcg/releases/delphes/3.5.1pre09-b30f0/x86_64-centos7-gcc12-opt")
    p2dir = DREAL / "cards/CMS_PhaseII"
    base = (p2dir / "CMS_PhaseII_Substructure_200PU.tcl").read_text()

    def inline_source(m):
        fp = p2dir / m.group(1).strip()
        return fp.read_text()

    base = re.sub(r"(?m)^\s*source\s+(\S+)\s*$", inline_source, base)
    base = base.replace(
        "set PileUpFile ../eos/cms/store/group/upgrade/delphes/PhaseII/MinBias_100k.pileup",
        f"set PileUpFile {HDIR}/MinBias_50k.pileup"
    )
    old_gen = """module FastJetFinder GenJetFinderAK8 {
  set InputArray NeutrinoFilter/filteredParticles
 
  set OutputArray jetsAK8

  # algorithm: 1 CDFJetClu, 2 MidPoint, 3 SIScone, 4 kt, 5 Cambridge/Aachen, 6 antikt
  set JetAlgorithm 6
  set ParameterR 0.8

  set JetPTMin 200.0
}"""
    new_gen = """module FastJetFinder GenJetFinderAK8 {
  set InputArray NeutrinoFilter/filteredParticles

  set OutputArray jetsAK8

  set JetAlgorithm 6
  set ParameterR 0.8
  set ComputeNsubjettiness 1
  set Beta 1.0
  set AxisMode 4
  set ComputeSoftDrop 1
  set BetaSoftDrop 0.0
  set SymmetryCutSoftDrop 0.1
  set R0SoftDrop 0.8

  set JetPTMin 20.0
}"""
    assert old_gen in base
    base = base.replace(old_gen, new_gen)
    for old_b, new_b in [
        ("  set ComputeTrimming 1", "  set ComputeTrimming 0"),
        ("  set ComputePruning 1", "  set ComputePruning 0"),
        ("  set JetPTMin 200.0", "  set JetPTMin 20.0"),
    ]:
        base = base.replace(old_b, new_b)

    # Add zero-cost sibling JES+2.5% module right after JetEnergyScalePUPPIAK8!
    jes_old = """module EnergyScale JetEnergyScalePUPPIAK8 {
  set InputArray FastJetFinderPUPPIAK8/jets
  set OutputArray jets

 # scale formula for jets
  set ScaleFormula {1.00}
}"""
    jes_new = jes_old + """

module EnergyScale JetEnergyScalePUPPIAK8JES25 {
  set InputArray FastJetFinderPUPPIAK8/jets
  set OutputArray jets

 # exact CRN +2.5% JES scale formula on identical PUPPI jets
  set ScaleFormula {1.025}
}"""
    assert jes_old in base
    base = base.replace(jes_old, jes_new)
    base = base.replace("  JetEnergyScalePUPPIAK8\n", "  JetEnergyScalePUPPIAK8\n  JetEnergyScalePUPPIAK8JES25\n")

    drop_common = [
        "  GenJetFinder\n", "  FastJetFinder\n", "  FastJetFinderPUPPI\n",
        "  JetEnergyScale\n", "  JetEnergyScalePUPPI\n",
        "  JetFlavorAssociation\n", "  JetFlavorAssociationAK8\n",
        "  JetFlavorAssociationPUPPI\n", "  JetFlavorAssociationPUPPIAK8\n",
        "  BTaggingLoose\n", "  BTaggingMedium\n", "  BTaggingTight\n",
        "  BTaggingLooseAK8\n", "  BTaggingMediumAK8\n", "  BTaggingTightAK8\n",
        "  BTaggingLoosePUPPI\n", "  BTaggingMediumPUPPI\n", "  BTaggingTightPUPPI\n",
        "  BTaggingLoosePUPPIAK8\n", "  BTaggingMediumPUPPIAK8\n", "  BTaggingTightPUPPIAK8\n",
        "  TauTagging\n", "  ScalarHT\n",
        "  PhotonFilter\n", "  PhotonIsolation\n", "  PhotonEfficiency\n",
        "  ElectronIsolation\n", "  ElectronEfficiency\n",
        "  MuonIsolation\n", "  MuonLooseIdEfficiency\n", "  MuonTightIdEfficiency\n",
        "  MissingET\n", "  PuppiMissingET\n", "  GenMissingET\n", "  GenPileUpMissingET\n",
        "  GenParticleFilter\n",
    ]
    for dm in drop_common:
        base = base.replace(dm, "")

    i_tw = base.index("module TreeWriter TreeWriter {")
    tw_withraw = """module TreeWriter TreeWriter {
  add Branch GenJetFinderAK8/jetsAK8 GenJetAK8 Jet
  add Branch JetEnergyScalePUPPIAK8/jets JetPUPPIAK8 Jet
  add Branch JetEnergyScalePUPPIAK8JES25/jets JetPUPPIAK8JES25 Jet
  add Branch JetEnergyScaleAK8/jets JetAK8 Jet
}
"""
    base_withraw = base[:i_tw] + tw_withraw

    base_fast = base[:i_tw] + """module TreeWriter TreeWriter {
  add Branch GenJetFinderAK8/jetsAK8 GenJetAK8 Jet
  add Branch JetEnergyScalePUPPIAK8/jets JetPUPPIAK8 Jet
  add Branch JetEnergyScalePUPPIAK8JES25/jets JetPUPPIAK8JES25 Jet
}
"""
    for dm in ("  FastJetFinderAK8\n", "  JetEnergyScaleAK8\n", "  TowerMerger\n", "  EFlowMergerAllTracks\n", "  EFlowMerger\n"):
        base_fast = base_fast.replace(dm, "")

    for mu in MUS:
        (CARDS / f"card_phase2_pu{mu}_fast.tcl").write_text(base_fast.replace("set MeanPileUp 200", f"set MeanPileUp {mu}"))
        (CARDS / f"card_phase2_pu{mu}_withraw.tcl").write_text(base_withraw.replace("set MeanPileUp 200", f"set MeanPileUp {mu}"))

def extract_6d(root_path, br):
    import uproot
    t = uproot.open(root_path)["Delphes"]
    pt = t[f"{br}/{br}.PT"].array(library="np")
    mass = t[f"{br}/{br}.Mass"].array(library="np")
    eta = t[f"{br}/{br}.Eta"].array(library="np")
    tau = t[f"{br}/{br}.Tau[5]"].array(library="np")
    nch = t[f"{br}/{br}.NCharged"].array(library="np")
    nneu = t[f"{br}/{br}.NNeutrals"].array(library="np")
    sd = t[f"{br}/{br}.SoftDroppedJet"].array(library="ak")
    n = len(pt)
    has = np.zeros(n, dtype=bool)
    F = np.zeros((n, 6), dtype=np.float32)
    for i in range(n):
        if len(pt[i]) == 0:
            continue
        has[i] = True
        t1 = float(tau[i][0][0]) if len(tau[i][0]) > 0 else 0.0
        t2 = float(tau[i][0][1]) if len(tau[i][0]) > 1 else 0.0
        tau21 = float(np.clip(t2 / max(t1, 1e-6), 0.0, 1.5))
        v = sd[i][0]
        e = float(v["fE"])
        p3 = v["fP"]
        px, py, pz = float(p3["fX"]), float(p3["fY"]), float(p3["fZ"])
        msd = float(np.sqrt(max(e*e - (px*px + py*py + pz*pz), 0.0)))
        F[i] = [max(float(mass[i][0]), 0.0), float(pt[i][0]), tau21, msd,
                float(nch[i][0]) + float(nneu[i][0]), abs(float(eta[i][0]))]
    return has, F

def gen_hepmc_task(spec):
    kind, sid, mode, n_ev, seed = spec
    out_h = HEPMC_DIR / f"{kind}_{sid:02d}.hepmc"
    if out_h.exists() and out_h.stat().st_size > 1_000_000:
        return (kind, sid, 0.0, True)
    t0 = time.time()
    if mode in ("monash", "zw"):
        subprocess.run([str(BASE / "gen_zjets_hepmc"), mode, str(n_ev), str(seed), str(out_h)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif mode == "herwig":
        wdir = HEPMC_DIR / f"hw_tmp_{sid:02d}"
        wdir.mkdir(parents=True, exist_ok=True)
        hw_bin = shutil.which("Herwig")
        hw_lib = str(Path(os.path.realpath(hw_bin)).parent.parent / "lib" / "Herwig")
        subprocess.run(["Herwig", "run", "-L", hw_lib, str(BASE / "hw_prod.run"), "-N", str(n_ev), "-s", str(seed)],
                       cwd=str(wdir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.move(str(wdir / "hw_events.hepmc"), str(out_h))
        shutil.rmtree(wdir, ignore_errors=True)
    return (kind, sid, time.time() - t0, False)

def run_delphes_task(task):
    kind, sid, mu, draw_idx, dseed, withraw = task
    out_npz = SHARDS_DIR / f"{kind}_s{sid:02d}_mu{mu}_d{draw_idx}.npz"
    if out_npz.exists():
        return (kind, sid, mu, draw_idx, 0.0, True)
    hepmc = HEPMC_DIR / f"{kind}_{sid:02d}.hepmc"
    card_base = CARDS / (f"card_phase2_pu{mu}_withraw.tcl" if withraw else f"card_phase2_pu{mu}_fast.tcl")
    tmp_card = SHARDS_DIR / f"tmp_{kind}_s{sid:02d}_mu{mu}_d{draw_idx}.tcl"
    tmp_root = SHARDS_DIR / f"tmp_{kind}_s{sid:02d}_mu{mu}_d{draw_idx}.root"
    tmp_card.write_text(f"set RandomSeed {dseed}\n\n" + card_base.read_text())
    t0 = time.time()
    subprocess.run(["DelphesHepMC2", str(tmp_card), str(tmp_root), str(hepmc)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = time.time() - t0
    hg, X = extract_6d(str(tmp_root), "GenJetAK8")
    hp, Y = extract_6d(str(tmp_root), "JetPUPPIAK8")
    hj, Yj = extract_6d(str(tmp_root), "JetPUPPIAK8JES25")
    save = {"hg": hg, "X": X, "hp": hp, "Y": Y, "hj": hj, "Y_jes": Yj, "cpu_s": np.float64(dt)}
    if withraw:
        hr, Yr = extract_6d(str(tmp_root), "JetAK8")
        save["hr"] = hr
        save["Y_raw"] = Yr
    np.savez_compressed(out_npz, **save)
    tmp_card.unlink(missing_ok=True)
    tmp_root.unlink(missing_ok=True)
    return (kind, sid, mu, draw_idx, dt, False)

def main():
    t_all = time.time()
    print("=== [1/4] Building self-contained CMS Phase-II PUPPI + CRN JES cards ===", flush=True)
    build_cards()

    # Define shared hard-scatter shards (1,000 events each):
    # - nom_py8: 32 shards (32,000 events; shards 1..16 paired k=2, shards 17..32 single k=1)
    # - tgt_py8:  6 shards (6,000 events; R1 closure + R5 JES + 85% R4 base)
    # - tgt_zw:   2 shards (2,000 events; 15% R4 hadronic W signal)
    # - tgt_hw7:  6 shards (6,000 events; R3 Herwig 7)
    # - ref_raw:  1 shard  (1,000 events; paired k=2 with raw AK8 kept for Supplement comparison)
    hepmc_specs = []
    for s in range(1, 33):
        hepmc_specs.append(("nom_py8", s, "monash", 1000, 810000 + s))
    for s in range(1, 7):
        hepmc_specs.append(("tgt_py8", s, "monash", 1000, 820000 + s))
    for s in range(1, 3):
        hepmc_specs.append(("tgt_zw", s, "zw", 1000, 830000 + s))
    for s in range(1, 7):
        hepmc_specs.append(("tgt_hw7", s, "herwig", 1000, 840000 + s))
    hepmc_specs.append(("ref_raw", 1, "monash", 1000, 850001))

    print(f"=== [2/4] Generating {len(hepmc_specs)} shared HepMC shards (47,000 hard-scatter events) ===", flush=True)
    t_gen0 = time.time()
    gen_cpu = {"monash": 0.0, "zw": 0.0, "herwig": 0.0}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(gen_hepmc_task, sp) for sp in hepmc_specs]
        for f in as_completed(futs):
            kind, sid, dt, cached = f.result()
            mode = "herwig" if kind == "tgt_hw7" else ("zw" if kind == "tgt_zw" else "monash")
            gen_cpu[mode] += dt
    t_gen_wall = time.time() - t_gen0
    print(f"  HepMC ready in {t_gen_wall:.1f}s wall (CPU-s: py8_monash={gen_cpu['monash']:.1f}s, py8_zw={gen_cpu['zw']:.1f}s, hw7={gen_cpu['herwig']:.1f}s)", flush=True)

    # Build fine-grained Delphes task queue ordered LONGEST FIRST (mu=200 -> 140 -> 60 -> 0) for perfect load balancing!
    tasks = []
    for mu in [200, 140, 60, 0]:
        # ref_raw paired (withraw=True)
        tasks.append(("ref_raw", 1, mu, 1, 901000 + mu*100 + 1, True))
        tasks.append(("ref_raw", 1, mu, 2, 951000 + mu*100 + 1, True))
        # nom_py8 shards 1..16 paired k=2
        for s in range(1, 17):
            tasks.append(("nom_py8", s, mu, 1, 910000 + mu*100 + s, False))
            tasks.append(("nom_py8", s, mu, 2, 960000 + mu*100 + s, False))
        # nom_py8 shards 17..32 single k=1
        for s in range(17, 33):
            tasks.append(("nom_py8", s, mu, 1, 910000 + mu*100 + s, False))
        # target shards single draw (all get built-in JES+2.5% too!)
        for s in range(1, 7):
            tasks.append(("tgt_py8", s, mu, 1, 920000 + mu*100 + s, False))
        for s in range(1, 3):
            tasks.append(("tgt_zw", s, mu, 1, 930000 + mu*100 + s, False))
        for s in range(1, 7):
            tasks.append(("tgt_hw7", s, mu, 1, 940000 + mu*100 + s, False))

    print(f"=== [3/4] Running {len(tasks)} Delphes Phase-II PUPPI tasks ({len(tasks)}k calls) on {N_WORKERS} workers ===", flush=True)
    t_del0 = time.time()
    delphes_cpu_by_mu = {m: 0.0 for m in MUS}
    delphes_n_by_mu = {m: 0 for m in MUS}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(run_delphes_task, tk) for tk in tasks]
        for f in as_completed(futs):
            kind, sid, mu, draw_idx, dt, cached = f.result()
            done_cnt += 1
            if kind != "ref_raw":
                delphes_cpu_by_mu[mu] += dt
                delphes_n_by_mu[mu] += 1000
            if done_cnt % 25 == 0 or done_cnt == len(tasks):
                el = time.time() - t_del0
                print(f"  Progress: {done_cnt:3d}/{len(tasks)} tasks done ({el:.0f}s elapsed)", flush=True)

    print("=== [4/4] Merging compact .npz datasets per mu and cleaning temporary HepMC/shards ===", flush=True)
    timing_ledger = {
        "hard_scatter_cpu_s": gen_cpu,
        "hard_scatter_wall_s": t_gen_wall,
        "delphes_puppi_cpu_s_by_mu": delphes_cpu_by_mu,
        "delphes_puppi_calls_by_mu": delphes_n_by_mu,
        "delphes_puppi_s_per_1k_by_mu": {str(m): delphes_cpu_by_mu[m] / max(delphes_n_by_mu[m]/1000.0, 1.0) for m in MUS},
        "total_wall_s": time.time() - t_all,
    }
    summary = {"timing": timing_ledger, "by_mu": {}}

    for mu in MUS:
        # Merge nom_py8 paired (1..16)
        Xp, Y1p, Y2p, Yjp, pass1p, pass2p, passjp = [], [], [], [], [], [], []
        for s in range(1, 17):
            d1 = np.load(SHARDS_DIR / f"nom_py8_s{s:02d}_mu{mu}_d1.npz")
            d2 = np.load(SHARDS_DIR / f"nom_py8_s{s:02d}_mu{mu}_d2.npz")
            ok_g = d1["hg"] & d2["hg"]
            # Check truth equality on valid GenJets
            max_diff = float(np.max(np.abs(d1["X"][ok_g] - d2["X"][ok_g])))
            assert max_diff < 1e-4, f"GenJet mismatch mu={mu} s={s}: {max_diff}"
            Xp.append(d1["X"][ok_g])
            Y1p.append(d1["Y"][ok_g])
            Y2p.append(d2["Y"][ok_g])
            Yjp.append(d1["Y_jes"][ok_g])
            pass1p.append(d1["hp"][ok_g])
            pass2p.append(d2["hp"][ok_g])
            passjp.append(d1["hj"][ok_g])

        # Merge nom_py8 extra singles (17..32)
        Xs, Y1s, Yjs, pass1s, passjs = [], [], [], [], []
        for s in range(17, 33):
            d1 = np.load(SHARDS_DIR / f"nom_py8_s{s:02d}_mu{mu}_d1.npz")
            ok_g = d1["hg"]
            Xs.append(d1["X"][ok_g])
            Y1s.append(d1["Y"][ok_g])
            Yjs.append(d1["Y_jes"][ok_g])
            pass1s.append(d1["hp"][ok_g])
            passjs.append(d1["hj"][ok_g])

        Xp, Y1p, Y2p, Yjp = np.vstack(Xp), np.vstack(Y1p), np.vstack(Y2p), np.vstack(Yjp)
        pass1p, pass2p, passjp = np.concatenate(pass1p), np.concatenate(pass2p), np.concatenate(passjp)
        Xs, Y1s, Yjs = np.vstack(Xs), np.vstack(Y1s), np.vstack(Yjs)
        pass1s, passjs = np.concatenate(pass1s), np.concatenate(passjs)

        np.savez_compressed(
            OUT_DIR / f"phase2_puppi_mu{mu}_nom.npz",
            X_pair=Xp, Y1_pair=Y1p, Y2_pair=Y2p, Y1_jes_pair=Yjp,
            pass1_pair=pass1p, pass2_pair=pass2p, passj_pair=passjp,
            X_extra=Xs, Y1_extra=Y1s, Y1_jes_extra=Yjs,
            pass1_extra=pass1s, passj_extra=passjs,
        )

        # Targets
        def merge_single(kind, n_sh):
            Xa, Ya, Yja, pa, pja = [], [], [], [], []
            for s in range(1, n_sh + 1):
                d = np.load(SHARDS_DIR / f"{kind}_s{s:02d}_mu{mu}_d1.npz")
                ok = d["hg"]
                Xa.append(d["X"][ok]); Ya.append(d["Y"][ok]); Yja.append(d["Y_jes"][ok])
                pa.append(d["hp"][ok]); pja.append(d["hj"][ok])
            return np.vstack(Xa), np.vstack(Ya), np.vstack(Yja), np.concatenate(pa), np.concatenate(pja)

        X_tp, Y_tp, Yj_tp, p_tp, pj_tp = merge_single("tgt_py8", 6)
        X_tw, Y_tw, Yj_tw, p_tw, pj_tw = merge_single("tgt_zw", 2)
        X_th, Y_th, Yj_th, p_th, pj_th = merge_single("tgt_hw7", 6)
        np.savez_compressed(
            OUT_DIR / f"phase2_puppi_mu{mu}_targets.npz",
            X_py8=X_tp, Y_py8=Y_tp, Y_py8_jes=Yj_tp, pass_py8=p_tp, pass_py8_jes=pj_tp,
            X_zw=X_tw, Y_zw=Y_tw, pass_zw=p_tw,
            X_hw7=X_th, Y_hw7=Y_th, pass_hw7=p_th,
        )

        # Raw reference
        dr1 = np.load(SHARDS_DIR / f"ref_raw_s01_mu{mu}_d1.npz")
        dr2 = np.load(SHARDS_DIR / f"ref_raw_s01_mu{mu}_d2.npz")
        ok_r = dr1["hg"] & dr2["hg"] & dr1["hp"] & dr2["hp"] & dr1["hr"] & dr2["hr"]
        np.savez_compressed(
            OUT_DIR / f"phase2_puppi_mu{mu}_rawref.npz",
            X=dr1["X"][ok_r], Y1_pup=dr1["Y"][ok_r], Y2_pup=dr2["Y"][ok_r],
            Y1_raw=dr1["Y_raw"][ok_r], Y2_raw=dr2["Y_raw"][ok_r],
        )

        ok_p = pass1p & pass2p
        jit_m = float(np.std(Y1p[ok_p, 0] - Y2p[ok_p, 0]) / np.sqrt(2.0))
        res_m = float(np.std(Xp[ok_p, 0] - Y1p[ok_p, 0]))
        jit_msd = float(np.std(Y1p[ok_p, 3] - Y2p[ok_p, 3]) / np.sqrt(2.0))
        res_msd = float(np.std(Xp[ok_p, 3] - Y1p[ok_p, 3]))
        jit_raw = float(np.std(dr1["Y_raw"][ok_r, 0] - dr2["Y_raw"][ok_r, 0]) / np.sqrt(2.0))
        summary["by_mu"][str(mu)] = {
            "n_pair": int(len(Xp)), "n_extra": int(len(Xs)),
            "ret_pair_pct": float(np.mean(ok_p) * 100.0),
            "puppi_m_gen_mean": float(np.mean(Xp[ok_p, 0])),
            "puppi_m_rec_mean": float(np.mean(Y1p[ok_p, 0])),
            "puppi_m_res_sd": res_m, "puppi_m_jit_sd": jit_m,
            "puppi_msd_res_sd": res_msd, "puppi_msd_jit_sd": jit_msd,
            "raw_m_rec_mean": float(np.mean(dr1["Y_raw"][ok_r, 0])),
            "raw_m_jit_sd": jit_raw,
        }
        print(f"  [MERGED mu={mu:3d}] n_pair={len(Xp)}, n_extra={len(Xs)}, ret={np.mean(ok_p)*100:.2f}% | "
              f"PUPPI m: gen={np.mean(Xp[ok_p,0]):.2f} rec={np.mean(Y1p[ok_p,0]):.2f} res={res_m:.2f} jit={jit_m:.2f} | "
              f"mSD: res={res_msd:.2f} jit={jit_msd:.2f} | RawAK8 m={np.mean(dr1['Y_raw'][ok_r,0]):.1f} jit={jit_raw:.2f}", flush=True)

    (OUT_DIR / "production_summary.json").write_text(json.dumps(summary, indent=2))
    # Clean large temporary HepMC & shard files once merged!
    shutil.rmtree(HEPMC_DIR, ignore_errors=True)
    shutil.rmtree(SHARDS_DIR, ignore_errors=True)
    print(f"=== ALL HL-LHC CMS PHASE-II PUPPI PRODUCTION DONE in {time.time()-t_all:.1f}s! ===", flush=True)

if __name__ == "__main__":
    main()
