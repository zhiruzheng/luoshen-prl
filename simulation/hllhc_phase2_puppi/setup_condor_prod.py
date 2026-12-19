import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    BASE = Path(os.environ.get("LUOSHEN_DATA_ROOT", str(Path(__file__).resolve().parents[2])))
    HDIR = BASE / "hllhc_pu"
    CDIR = HDIR / "condor_prod"
    HEPMC_DIR = HDIR / "hepmc_shared"
    SHARDS_DIR = HDIR / "prod_shards"
    OUT_DIR = HDIR / "prod_data"

    shutil.rmtree(HEPMC_DIR, ignore_errors=True)
    shutil.rmtree(SHARDS_DIR, ignore_errors=True)
    for d in (CDIR / "logs", HEPMC_DIR, SHARDS_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    for _p in (Path(__file__).resolve().parent, HDIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import run_hllhc_production as rhp
    rhp.build_cards()

    hepmc_rows = []
    for s in range(1, 33):
        hepmc_rows.append(f"nom_py8 {s:02d} monash 1000 {810000 + s}")
    for s in range(1, 7):
        hepmc_rows.append(f"tgt_py8 {s:02d} monash 1000 {820000 + s}")
    for s in range(1, 3):
        hepmc_rows.append(f"tgt_zw {s:02d} zw 1000 {830000 + s}")
    for s in range(1, 7):
        hepmc_rows.append(f"tgt_hw7 {s:02d} herwig 1000 {840000 + s}")
    hepmc_rows.append("ref_raw 01 monash 1000 850001")
    (CDIR / "hepmc_args.txt").write_text("\n".join(hepmc_rows) + "\n")

    hepmc_sh = f'''#!/bin/bash
    set -eo pipefail
    source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc12-opt/setup.sh
    KIND=$1; SID=$2; MODE=$3; NEV=$4; SEED=$5
    OUT="{HEPMC_DIR}/${{KIND}}_${{SID}}.hepmc"
    TIME_OUT="{HEPMC_DIR}/${{KIND}}_${{SID}}.time"
    TMPD="/tmp/hllhc_gen_${{USER}}_$$_${{KIND}}_${{SID}}"
    mkdir -p "$TMPD"
    trap 'rm -rf "$TMPD"' EXIT
    T0=$(date +%s.%N)
    if [ "$MODE" = "monash" ] || [ "$MODE" = "zw" ]; then
      "{BASE}/gen_zjets_hepmc" "$MODE" "$NEV" "$SEED" "$TMPD/ev.hepmc" >/dev/null
      mv "$TMPD/ev.hepmc" "$OUT"
    elif [ "$MODE" = "herwig" ]; then
      HW_LIB=$(dirname $(dirname $(readlink -f $(which Herwig))))/lib/Herwig
      (cd "$TMPD" && Herwig run -L "$HW_LIB" "{BASE}/hw_prod.run" -N "$NEV" -s "$SEED" >/dev/null 2>&1)
      mv "$TMPD/hw_events.hepmc" "$OUT"
    fi
    T1=$(date +%s.%N)
    python3 -c "print(float('$T1') - float('$T0'))" > "$TIME_OUT"
    '''
    (CDIR / "worker_hepmc.sh").write_text(hepmc_sh)
    os.chmod(CDIR / "worker_hepmc.sh", 0o755)

    hepmc_sub = f'''executable = {CDIR}/worker_hepmc.sh
    arguments = $(kind) $(sid) $(mode) $(nev) $(seed)
    output = {CDIR}/logs/hepmc_$(kind)_$(sid).out
    error = {CDIR}/logs/hepmc_$(kind)_$(sid).err
    log = {CDIR}/logs/hepmc.log
    request_cpus = 1
    request_memory = 2500
    queue kind,sid,mode,nev,seed from {CDIR}/hepmc_args.txt
    '''
    (CDIR / "hepmc.sub").write_text(hepmc_sub)

    del_rows = []
    for mu in [200, 140, 60, 0]:
        del_rows.append(f"ref_raw 01 {mu} 1 {901000 + mu*100 + 1} 1")
        del_rows.append(f"ref_raw 01 {mu} 2 {951000 + mu*100 + 1} 1")
        for s in range(1, 17):
            del_rows.append(f"nom_py8 {s:02d} {mu} 1 {910000 + mu*100 + s} 0")
            del_rows.append(f"nom_py8 {s:02d} {mu} 2 {960000 + mu*100 + s} 0")
        for s in range(17, 33):
            del_rows.append(f"nom_py8 {s:02d} {mu} 1 {910000 + mu*100 + s} 0")
        for s in range(1, 7):
            del_rows.append(f"tgt_py8 {s:02d} {mu} 1 {920000 + mu*100 + s} 0")
        for s in range(1, 3):
            del_rows.append(f"tgt_zw {s:02d} {mu} 1 {930000 + mu*100 + s} 0")
        for s in range(1, 7):
            del_rows.append(f"tgt_hw7 {s:02d} {mu} 1 {940000 + mu*100 + s} 0")
    (CDIR / "delphes_args.txt").write_text("\n".join(del_rows) + "\n")

    delphes_sh = f'''#!/bin/bash
    set -eo pipefail
    source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc12-opt/setup.sh
    KIND=$1; SID=$2; MU=$3; DRAW=$4; SEED=$5; WITHRAW=$6
    OUT="{SHARDS_DIR}/${{KIND}}_s${{SID}}_mu${{MU}}_d${{DRAW}}.npz"
    if [ -f "$OUT" ]; then exit 0; fi
    HEPMC="{HEPMC_DIR}/${{KIND}}_${{SID}}.hepmc"
    if [ "$WITHRAW" = "1" ]; then
      CARD="{HDIR}/cards/card_phase2_pu${{MU}}_withraw.tcl"
    else
      CARD="{HDIR}/cards/card_phase2_pu${{MU}}_fast.tcl"
    fi
    TMPD="/tmp/hllhc_del_${{USER}}_$$_${{KIND}}_${{SID}}_m${{MU}}_d${{DRAW}}"
    mkdir -p "$TMPD"
    trap 'rm -rf "$TMPD"' EXIT
    printf "set RandomSeed %s\n\n" "$SEED" | cat - "$CARD" > "$TMPD/c.tcl"
    T0=$(date +%s.%N)
    DelphesHepMC2 "$TMPD/c.tcl" "$TMPD/out.root" "$HEPMC" >/dev/null 2>&1
    T1=$(date +%s.%N)
    DT=$(python3 -c "print(float('$T1') - float('$T0'))")
    python3 "{CDIR}/extract_one.py" "$TMPD/out.root" "$TMPD/out.npz" "$DT" "$WITHRAW"
    mv "$TMPD/out.npz" "$OUT"
    '''
    (CDIR / "worker_delphes.sh").write_text(delphes_sh)
    os.chmod(CDIR / "worker_delphes.sh", 0o755)

    delphes_sub = f'''executable = {CDIR}/worker_delphes.sh
    arguments = $(kind) $(sid) $(mu) $(draw) $(seed) $(withraw)
    output = {CDIR}/logs/del_$(kind)_$(sid)_m$(mu)_d$(draw).out
    error = {CDIR}/logs/del_$(kind)_$(sid)_m$(mu)_d$(draw).err
    log = {CDIR}/logs/delphes.log
    request_cpus = 1
    request_memory = 2500
    queue kind,sid,mu,draw,seed,withraw from {CDIR}/delphes_args.txt
    '''
    (CDIR / "delphes.sub").write_text(delphes_sub)
    print(f"Prepared HTCondor production: {len(hepmc_rows)} HepMC jobs + {len(del_rows)} Delphes jobs!")


if __name__ == "__main__":
    main()
