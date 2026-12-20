#!/bin/bash
set -eo pipefail
export PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc" LD_LIBRARY_PATH="$BASE/lib:$LD_LIBRARY_PATH"
mkdir -p axes
run_axes(){
 local name=$1 n=$3 gen=$4 cut=$6 win=$7
 if [[ -e axes/$name.done ]];then return;fi
 local f=/dev/shm/ls_qq_$BASHPID
 mkfifo "$f"
 /usr/bin/python3 hepmc_axes.py < "$f" > axes/$name.txt &
 local pid=$!
 LD_PRELOAD="$BASE/lib/libpythia8.so" ./generator zw "$n" "$gen" "$f" "$cut" "$win" "axes/$name.side" >"axes/$name.log" 2>&1
 wait "$pid";unlink "$f"
 cmp "axes/$name.side" "regen/$name/truth.txt"
 test "$(wc -l < axes/$name.txt)" == "$n"
 awk '$1=="nan"{a++}END {print a+0}' "axes/$name.txt"|tee "axes/$name.done"
}
export -f run_axes
awk '$2=="zw"' run2.jobs | xargs -P1 -n9 bash -ec 'run_axes "$@"' --
