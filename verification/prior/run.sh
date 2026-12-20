#!/bin/bash
set -eo pipefail
export PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc"
export LD_LIBRARY_PATH="$BASE/lib:$LD_LIBRARY_PATH"
mkdir -p regen
simulate_group(){
  local name=$1 channel=$2 n=$3 gen=$4 first=$5 cut=$6 win=$7 second=$8 jes=$9
  local work=regen/$name fifo="/dev/shm/ls112_$BASHPID" card="$BASE/original/simulation/run2_cms"
  if [[ -s "$work/done" ]];then echo "$name exists";return;fi
  mkdir "$work"
  mkdir "$fifo"; mkfifo "$fifo/input"
  local streams=(d1) seeds=("$first")
  if [[ $second != 0 ]];then streams+=(d2);seeds+=("$second");fi
  if [[ $jes != 0 ]];then streams+=(jes);seeds+=("$first");fi
  local pipes=() jobs=() j k template
  local start=$SECONDS
  for j in "${!streams[@]}";do
    k=${streams[j]}; template=card_cms_prod.tcl
    if [[ $k == jes ]];then template=card_cms_prod_jes25.tcl;fi
    mkfifo "$fifo/$k";pipes+=("$fifo/$k")
    printf 'set RandomSeed %d\n\n' "${seeds[j]}"|cat - "$card/$template" > "$work/$k.tcl"
    ./reader "$work/$k.tcl" "$work/$k.root" - < "$fifo/$k" >"$work/$k.log" 2>&1 &
    jobs+=($!)
  done
  tee "${pipes[@]}" < "$fifo/input" >/dev/null & jobs+=($!)
  LD_PRELOAD="$BASE/lib/libpythia8.so" ./generator "$channel" "$n" "$gen" "$fifo/input" "$cut" "$win" "$work/truth.txt" > "$work/generator.log" 2>&1
  for j in "${jobs[@]}";do wait "$j";done
  unlink "$fifo/input";for k in "${pipes[@]}";do unlink "$k";done
  rmdir "$fifo"
  test "$(wc -l <"$work/truth.txt")" == "$n"
  echo "$* $((SECONDS-start))" |tee "$work/done"
}
export -f simulate_group
if [[ "$1" == test ]];then simulate_group probe zw 30 600001 650001 default default 300001 1
else xargs -P "$2" -n 9 bash -eo pipefail -c 'simulate_group "$@"' _ < "$1"
fi
