#!/usr/bin/env bash
# Reproducible compilation and execution recipe for standalone Geant4 11.2.0 (FTFP_BERT)
# full-shower paired (k=2) detector simulation and cell-level MinBias premixing.
# Requires CERN LCG_105 (Geant4 11.2.0, FastJet 3.4.1, FastJetContrib, HepMC2, Pythia 8.310, Herwig 7.2.3).
set -euo pipefail

LCG_VIEW="${LCG_VIEW:-/cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc12-opt}"
source "${LCG_VIEW}/setup.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
mkdir -p "${BUILD_DIR}"

echo "[1/3] Compiling gen_minbias_hepmc (Pythia 8.310 SoftQCD:inelastic)..."
g++ -O3 -std=c++17 -Wall -Wextra \
  "${SCRIPT_DIR}/gen_minbias_hepmc.cc" \
  $(pythia8-config --cflags --libs) \
  -I"${LCG_VIEW}/include" -L"${LCG_VIEW}/lib" -L"${LCG_VIEW}/lib64" \
  -Wl,-rpath,"${LCG_VIEW}/lib" -lHepMC \
  -o "${BUILD_DIR}/gen_minbias_hepmc"

echo "[2/3] Compiling g4_cms_sim_v2 (Geant4 11.2.0 FTFP_BERT + FastJet 3.4.1 + FastJetContrib)..."
g++ -O3 -std=c++17 -Wall -Wextra \
  "${SCRIPT_DIR}/g4_cms_sim_v2.cc" \
  $(geant4-config --cflags --libs) \
  $(fastjet-config --cxxflags --libs) \
  -I"${LCG_VIEW}/include" -L"${LCG_VIEW}/lib" -L"${LCG_VIEW}/lib64" \
  -Wl,-rpath,"${LCG_VIEW}/lib" \
  -lfastjetcontribfragile -lHepMC \
  -o "${BUILD_DIR}/g4_cms_sim_v2"

echo "[3/3] Built binaries under ${BUILD_DIR}:"
ls -lh "${BUILD_DIR}/gen_minbias_hepmc" "${BUILD_DIR}/g4_cms_sim_v2"
echo ""
echo "Example usage:"
echo "  1) Single-particle 50 GeV calibration + 118/118 zero-overlap geometry check:"
echo "     ${BUILD_DIR}/g4_cms_sim_v2 calib 100 0 1.0"
echo "  2) Generate 20,000 Geant4 SoftQCD:inelastic MinBias showers:"
echo "     ${BUILD_DIR}/gen_minbias_hepmc 500 9001 mb_s0.hepmc"
echo "     ${BUILD_DIR}/g4_cms_sim_v2 minbias mb_s0.hepmc mb_s0.bin 500 9001 126.4436 1.0"
echo "  3) Paired hard-scatter simulation with 4-way ANOVA premixing (mu = 0, 40, 140, 200):"
echo "     ${BUILD_DIR}/g4_cms_sim_v2 pair_pu py8_shard.hepmc mb_lib_20k.bin shard.tsv 100 10001 126.4436 1.0"
echo "  4) Complete statistical closures (V9 Stage C & V10 Selective Resimulation):"
echo "     LUOSHEN_G4_RUN_ROOT=/path/to/g4_prl_run python3 ../../experiments/run_inpac_v9_geant4_closure.py"
echo "     LUOSHEN_G4_RUN_ROOT=/path/to/g4_prl_run python3 ../../experiments/run_inpac_v10_selective_pu.py"
