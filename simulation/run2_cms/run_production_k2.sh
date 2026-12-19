#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc12-opt/setup.sh
set -eo pipefail
cd ${LUOSHEN_DATA_ROOT:-$(pwd)}

mkdir -p prod_shards prod_tmp prod_data
rm -rf prod_shards/* prod_tmp/*

T_START=$(date +%s)
echo "=== [$(date +%T)] PHASE A: Nominal Pythia 8.310 Monash k=2 (24 shards x 2000 = 48,000 pairs + 12,000 CRN JES+2.5%) ==="

run_nom_shard() {
    local s=$1
    local tag=$(printf "%02d" "$s")
    local wdir="prod_tmp/nom_${tag}"
    mkdir -p "$wdir"
    local py_seed=$((100001 + s))
    local d1_seed=$((200001 + s))
    local d2_seed=$((300001 + s))

    ./gen_zjets_hepmc monash 2000 "$py_seed" "${wdir}/ev.hepmc" >/dev/null
    printf "set RandomSeed %d\n\n" "$d1_seed" | cat - card_cms_prod.tcl > "${wdir}/c1.tcl"
    printf "set RandomSeed %d\n\n" "$d2_seed" | cat - card_cms_prod.tcl > "${wdir}/c2.tcl"
    DelphesHepMC2 "${wdir}/c1.tcl" "${wdir}/d1.root" "${wdir}/ev.hepmc" >/dev/null 2>&1
    DelphesHepMC2 "${wdir}/c2.tcl" "${wdir}/d2.root" "${wdir}/ev.hepmc" >/dev/null 2>&1

    if [ "$s" -lt 6 ]; then
        printf "set RandomSeed %d\n\n" "$d1_seed" | cat - card_cms_prod_jes25.tcl > "${wdir}/cj.tcl"
        DelphesHepMC2 "${wdir}/cj.tcl" "${wdir}/dj.root" "${wdir}/ev.hepmc" >/dev/null 2>&1
        python3 extract_k2_shard.py pair "prod_shards/nom_${tag}.npz" "${wdir}/d1.root" "${wdir}/d2.root" "${wdir}/dj.root"
    else
        python3 extract_k2_shard.py pair "prod_shards/nom_${tag}.npz" "${wdir}/d1.root" "${wdir}/d2.root" NONE
    fi
    rm -rf "$wdir"
}

pids=()
for s in $(seq 0 23); do
    run_nom_shard "$s" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "=== [$(date +%T)] PHASE A DONE (elapsed $(( $(date +%s) - T_START ))s) ==="

echo "=== [$(date +%T)] PHASE B: Observed Pythia8 Closure (16k), A14+JES25 (16k), Z+W(->qq) (6k) (24 parallel shards) ==="

run_obs_pythia() {
    local mode=$1
    local s=$2
    local nev=$3
    local py_seed=$4
    local d_seed=$5
    local out_nom=$6
    local out_jes=$7
    local d_jes_seed=$8
    local wdir="prod_tmp/obs_${mode}_${s}"
    mkdir -p "$wdir"

    ./gen_zjets_hepmc "$mode" "$nev" "$py_seed" "${wdir}/ev.hepmc" >/dev/null
    printf "set RandomSeed %d\n\n" "$d_seed" | cat - card_cms_prod.tcl > "${wdir}/c.tcl"
    DelphesHepMC2 "${wdir}/c.tcl" "${wdir}/d.root" "${wdir}/ev.hepmc" >/dev/null 2>&1
    python3 extract_k2_shard.py single "$out_nom" "${wdir}/d.root"

    if [ "$out_jes" != "NONE" ]; then
        printf "set RandomSeed %d\n\n" "$d_jes_seed" | cat - card_cms_prod_jes25.tcl > "${wdir}/cj.tcl"
        DelphesHepMC2 "${wdir}/cj.tcl" "${wdir}/dj.root" "${wdir}/ev.hepmc" >/dev/null 2>&1
        python3 extract_k2_shard.py single "$out_jes" "${wdir}/dj.root"
    fi
    rm -rf "$wdir"
}

pids=()
for s in $(seq 0 9); do
    tag=$(printf "%02d" "$s")
    run_obs_pythia monash "$s" 1600 $((400001 + s)) $((450001 + s)) "prod_shards/obs_closure_${tag}.npz" NONE 0 &
    pids+=($!)
done
for s in $(seq 0 9); do
    tag=$(printf "%02d" "$s")
    run_obs_pythia a14 "$s" 1600 $((500001 + s)) $((550001 + s)) "prod_shards/obs_a14_nom_${tag}.npz" "prod_shards/obs_a14_jes_${tag}.npz" $((580001 + s)) &
    pids+=($!)
done
for s in $(seq 0 3); do
    tag=$(printf "%02d" "$s")
    run_obs_pythia zw "$s" 1500 $((600001 + s)) $((650001 + s)) "prod_shards/obs_zw_${tag}.npz" NONE 0 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "=== [$(date +%T)] PHASE B DONE (elapsed $(( $(date +%s) - T_START ))s) ==="

echo "=== [$(date +%T)] PHASE C: Real C++ Herwig 7.2.3 Cluster Hadronization + JES25 (16 shards x 1000 = 16,000 events) ==="
HERWIG_SHARE=$(dirname $(dirname $(readlink -f $(which Herwig))))/share/Herwig
HERWIG_LIB=$(dirname $(dirname $(readlink -f $(which Herwig))))/lib/Herwig

cat > prod_herwig_zjet.in << "EOF"
read snippets/PPCollider.in
cd /Herwig/EventHandlers
set EventHandler:LuminosityFunction:Energy 14000.0*GeV
cd /Herwig/Cuts
set JetKtCut:MinKT 180.0*GeV
cd /Herwig/MatrixElements
insert SubProcess:MatrixElements[0] MEZJet
set MEZJet:ZDecay Neutrinos
set MEZJet:GammaZ Z
read snippets/HepMC.in
set /Herwig/Analysis/HepMC:PrintEvent 2000
set /Herwig/Analysis/HepMC:Filename hw_events.hepmc
cd /Herwig/Generators
set EventGenerator:NumberOfEvents 1000
set EventGenerator:RandomNumberGenerator:Seed 31122001
set EventGenerator:PrintEvent 1000
saverun hw_prod EventGenerator
EOF
Herwig read --repo "$HERWIG_SHARE/HerwigDefaults.rpo" -I "$HERWIG_SHARE" -L "$HERWIG_LIB" prod_herwig_zjet.in >/dev/null 2>&1

run_obs_herwig() {
    local s=$1
    local tag=$(printf "%02d" "$s")
    local wdir="prod_tmp/hw_${tag}"
    mkdir -p "$wdir"
    local hw_seed=$((700001 + s))
    local d_nom_seed=$((750001 + s))
    local d_jes_seed=$((780001 + s))

    (cd "$wdir" && Herwig run -L "$HERWIG_LIB" ../../hw_prod.run -N 1000 -s "$hw_seed" >/dev/null 2>&1)
    printf "set RandomSeed %d\n\n" "$d_nom_seed" | cat - card_cms_prod.tcl > "${wdir}/c.tcl"
    printf "set RandomSeed %d\n\n" "$d_jes_seed" | cat - card_cms_prod_jes25.tcl > "${wdir}/cj.tcl"
    DelphesHepMC2 "${wdir}/c.tcl" "${wdir}/d.root" "${wdir}/hw_events.hepmc" >/dev/null 2>&1
    DelphesHepMC2 "${wdir}/cj.tcl" "${wdir}/dj.root" "${wdir}/hw_events.hepmc" >/dev/null 2>&1
    python3 extract_k2_shard.py single "prod_shards/obs_hw_nom_${tag}.npz" "${wdir}/d.root"
    python3 extract_k2_shard.py single "prod_shards/obs_hw_jes_${tag}.npz" "${wdir}/dj.root"
    rm -rf "$wdir"
}

pids=()
for s in $(seq 0 15); do
    run_obs_herwig "$s" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "=== [$(date +%T)] PHASE C DONE (elapsed $(( $(date +%s) - T_START ))s) ==="

echo "=== [$(date +%T)] PHASE D: Merge & Audit Production Datasets ==="
python3 merge_prod_data.py
rm -rf prod_shards prod_tmp smoke* sm_z* sm_zw* hw_smoke*
ls -lh prod_data/
echo "=== [$(date +%T)] ALL PRODUCTION COMPLETE (total elapsed $(( $(date +%s) - T_START ))s) ==="
