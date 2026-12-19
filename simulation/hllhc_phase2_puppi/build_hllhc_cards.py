import os
import re
from pathlib import Path


def main() -> None:
    DREAL = Path("/cvmfs/sft.cern.ch/lcg/releases/delphes/3.5.1pre09-b30f0/x86_64-centos7-gcc12-opt")
    p2dir = DREAL / "cards/CMS_PhaseII"
    base = (p2dir / "CMS_PhaseII_Substructure_200PU.tcl").read_text()

    def inline_source(m):
        rel = m.group(1).strip()
        fp = p2dir / rel
        assert fp.exists(), f"Missing sourced tcl: {fp}"
        print(f"  Inlining {rel} ({fp.stat().st_size} bytes)")
        return fp.read_text()

    base = re.sub(r"(?m)^\s*source\s+(\S+)\s*$", inline_source, base)

    assert "set PileUpFile ../eos/cms/store/group/upgrade/delphes/PhaseII/MinBias_100k.pileup" in base
    data_root = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parents[2])))
    base = base.replace(
        "set PileUpFile ../eos/cms/store/group/upgrade/delphes/PhaseII/MinBias_100k.pileup",
        f"set PileUpFile {data_root / 'hllhc_pu/MinBias_50k.pileup'}"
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

    drop_mods = [
        "  GenJetFinder\n",
        "  FastJetFinder\n",
        "  FastJetFinderPUPPI\n",
        "  JetEnergyScale\n",
        "  JetEnergyScalePUPPI\n",
        "  JetFlavorAssociation\n",
        "  JetFlavorAssociationAK8\n",
        "  JetFlavorAssociationPUPPI\n",
        "  JetFlavorAssociationPUPPIAK8\n",
        "  BTaggingLoose\n", "  BTaggingMedium\n", "  BTaggingTight\n",
        "  BTaggingLooseAK8\n", "  BTaggingMediumAK8\n", "  BTaggingTightAK8\n",
        "  BTaggingLoosePUPPI\n", "  BTaggingMediumPUPPI\n", "  BTaggingTightPUPPI\n",
        "  BTaggingLoosePUPPIAK8\n", "  BTaggingMediumPUPPIAK8\n", "  BTaggingTightPUPPIAK8\n",
        "  TauTagging\n",
        "  ScalarHT\n",
    ]
    for dm in drop_mods:
        base = base.replace(dm, "")

    i_tw = base.index("module TreeWriter TreeWriter {")
    slim_tw = """module TreeWriter TreeWriter {
      add Branch GenJetFinderAK8/jetsAK8 GenJetAK8 Jet
      add Branch JetEnergyScalePUPPIAK8/jets JetPUPPIAK8 Jet
      add Branch JetEnergyScaleAK8/jets JetAK8 Jet
    }
    """
    base = base[:i_tw] + slim_tw

    out_dir = data_root / "hllhc_pu/cards"
    out_dir.mkdir(parents=True, exist_ok=True)

    for mu in [0, 60, 140, 200]:
        c_txt = base.replace("set MeanPileUp 200", f"set MeanPileUp {mu}")
        (out_dir / f"card_phase2_pu{mu}.tcl").write_text(c_txt)
        old_jes_blk = """module EnergyScale JetEnergyScalePUPPIAK8 {
      set InputArray FastJetFinderPUPPIAK8/jets
      set OutputArray jets

     # scale formula for jets
      set ScaleFormula {1.00}
    }"""
        new_jes_blk = """module EnergyScale JetEnergyScalePUPPIAK8 {
      set InputArray FastJetFinderPUPPIAK8/jets
      set OutputArray jets

     # scale formula for jets (+2.5% JES shift)
      set ScaleFormula {1.025}
    }"""
        assert old_jes_blk in c_txt
        c_jes = c_txt.replace(old_jes_blk, new_jes_blk)
        (out_dir / f"card_phase2_pu{mu}_jes25.tcl").write_text(c_jes)

    print("Self-contained CMS Phase-II PUPPI cards built cleanly!")


if __name__ == "__main__":
    main()
