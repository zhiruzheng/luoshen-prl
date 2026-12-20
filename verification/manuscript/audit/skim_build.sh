#!/bin/bash
set -euo pipefail
TOP=$(cd "$(dirname "$0")/../.." && pwd)
export TMPDIR=/dev/shm LD_LIBRARY_PATH=$BASE/lib:$LD_LIBRARY_PATH
mkdir -p "$TOP/compute/bin"
$CXX -O2 $(root-config --cflags) -I"$DEL" -I"$DEL/external" "$TOP/manuscript/audit/skim.cc" -L"$BASE/lib" -Wl,--no-as-needed -lDelphes $(root-config --libs) -lEG -o "$TOP/compute/bin/skim"
"$TOP/compute/bin/skim" "$BASE/regen/nom_00/d1.root" "$TOP/compute/skim.raw" GenJet Jet
