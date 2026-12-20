#!/bin/bash
set -euo pipefail
if [[ "$1" == speed && -f "$(dirname "$0")/../../compute/defer_benchmark" ]]; then
    echo "Production-size timing benchmark omitted. No new timing or tracking results."
    exit 0
fi
unset LS_STUDY
source "$(dirname "$0")/g4_env.sh"
cd "$TOP"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "Time and resource envelope"
date -u
df -h /dev/shm
free -m
exec python -u manuscript/audit/run_detector.py "$@"
