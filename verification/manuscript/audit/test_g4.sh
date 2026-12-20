#!/bin/bash
source "$(dirname "$0")/g4_env.sh"
work=$W/pilot01
mkdir -p "$work"
cd "$work"
df -h /dev/shm
free -m
echo "running smoke jobs"
LD_PRELOAD="$BASE/lib/libpythia8.so" "$W/bin/minbias" 16 70210011 mb.hepmc >mbgen.log 2>&1
LD_PRELOAD="$BASE/lib/libpythia8.so" "$BASE/generator" monash 4 71210011 hard.hepmc default default hard.truth >hardgen.log 2>&1
timer(){
 /usr/bin/python3 - "$@" <<'PY'
import subprocess,resource,time,sys
s=time.perf_counter()
with open(sys.argv[1]+'.log','w') as f:
 r=subprocess.run(sys.argv[2:],stdout=f,stderr=subprocess.STDOUT)
a=resource.getrusage(resource.RUSAGE_CHILDREN)
print(sys.argv[1],r.returncode, round(time.perf_counter()-s,4),a.ru_utime,a.ru_stime,a.ru_maxrss,flush=True)
sys.exit(r.returncode)
PY
}
timer calib "$W/bin/geant" calib 3 112771 1.0
timer minbias "$W/bin/geant" minbias mb.hepmc mb.bin 16 70210012 126.4436 1.0
timer hard "$W/bin/geant" pair_pu hard.hepmc mb.bin pair.tsv 4 71210012 126.4436 1.0
wc -l pair.tsv
sha256sum hard.hepmc mb.hepmc pair.tsv
tail -n 3 hard.log
