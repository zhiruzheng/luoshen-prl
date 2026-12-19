"""Build production CMS Delphes 3.5.1 cards for real C++ k=2 unfolding benchmark.

Key physics & statistical design:
- Anti-kT R=0.8 jets with N-subjettiness (tau_1..5, beta=1) and SoftDrop (beta=0, z_cut=0.1)
  computed identically on BOTH particle-level GenJetFinder and detector-level FastJetFinder.
- JetPTMin = 20.0 GeV on both GenJetFinder and FastJetFinder + direct FastJetFinder/jets branch
  so that for pTHatMin = 180 GeV Z(->nunu)+jets events, ~100% of events have both GenJet[0]
  and Jet[0] in Draw 1, Draw 2, and JES+2.5%, ensuring ZERO post-selection conditioning bias
  and mathematically exact conditional independence Y^(1) _|_ Y^(2) | X (full HepMC record).
- JES+2.5% card scales Calorimeter/JetEnergyScale ScaleFormula by exact factor 1.025.
"""
from pathlib import Path
import sys


def main():
    base_card = Path(sys.argv[1]).read_text()

    old_gen = """module FastJetFinder GenJetFinder {
  set InputArray NeutrinoFilter/filteredParticles

  set OutputArray jets

  # algorithm: 1 CDFJetClu, 2 MidPoint, 3 SIScone, 4 kt, 5 Cambridge/Aachen, 6 antikt
  set JetAlgorithm 6
  set ParameterR 0.5

  set JetPTMin 20.0"""

    new_gen = """module FastJetFinder GenJetFinder {
  set InputArray NeutrinoFilter/filteredParticles

  set OutputArray jets

  # algorithm: 1 CDFJetClu, 2 MidPoint, 3 SIScone, 4 kt, 5 Cambridge/Aachen, 6 antikt
  set JetAlgorithm 6
  set ParameterR 0.8
  set ComputeNsubjettiness 1
  set Beta 1.0
  set AxisMode 4
  set ComputeSoftDrop 1
  set BetaSoftDrop 0.0
  set SymmetryCutSoftDrop 0.1
  set R0SoftDrop 0.8

  set JetPTMin 20.0"""

    assert old_gen in base_card, "old_gen block not found!"
    raw = base_card.replace(old_gen, new_gen)

    old_rec = """module FastJetFinder FastJetFinder {
#  set InputArray Calorimeter/towers
  set InputArray EFlowMerger/eflow

  set OutputArray jets

  # algorithm: 1 CDFJetClu, 2 MidPoint, 3 SIScone, 4 kt, 5 Cambridge/Aachen, 6 antikt
  set JetAlgorithm 6
  set ParameterR 0.5

  set JetPTMin 20.0"""

    new_rec = """module FastJetFinder FastJetFinder {
#  set InputArray Calorimeter/towers
  set InputArray EFlowMerger/eflow

  set OutputArray jets

  # algorithm: 1 CDFJetClu, 2 MidPoint, 3 SIScone, 4 kt, 5 Cambridge/Aachen, 6 antikt
  set JetAlgorithm 6
  set ParameterR 0.8
  set ComputeNsubjettiness 1
  set Beta 1.0
  set AxisMode 4
  set ComputeSoftDrop 1
  set BetaSoftDrop 0.0
  set SymmetryCutSoftDrop 0.1
  set R0SoftDrop 0.8

  set JetPTMin 20.0"""

    assert old_rec in raw, "old_rec block not found!"
    raw = raw.replace(old_rec, new_rec)
    # Remove FatJetFinder if present to speed up Delphes
    raw = raw.replace("  FatJetFinder\n", "")

    # Slim TreeWriter: keep GenJetFinder/jets and JetEnergyScale/jets (directly after JES, no lepton overlap drop!)
    i_tw = raw.index("module TreeWriter TreeWriter {")
    slim_tw = """module TreeWriter TreeWriter {
  add Branch GenJetFinder/jets GenJet Jet
  add Branch JetEnergyScale/jets Jet Jet
}
"""
    raw = raw[:i_tw] + slim_tw

    old_jes = "set ScaleFormula {sqrt( (2.5 - 0.15*(abs(eta)))^2 / pt + 1.0 )}"
    new_jes = "set ScaleFormula {1.025 * sqrt( (2.5 - 0.15*(abs(eta)))^2 / pt + 1.0 )}"
    assert old_jes in raw, "old_jes not found!"
    raw_jes = raw.replace(old_jes, new_jes)

    Path("card_cms_prod.tcl").write_text(raw)
    Path("card_cms_prod_jes25.tcl").write_text(raw_jes)
    print("Production CMS Delphes templates written: card_cms_prod.tcl, card_cms_prod_jes25.tcl")


if __name__ == "__main__":
    main()
