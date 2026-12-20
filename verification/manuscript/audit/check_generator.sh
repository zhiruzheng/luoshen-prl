#!/bin/bash
# Temporary native build of the preserved generation source. No historical executable is invoked.
set -euo pipefail
top=$(cd "$(dirname "$0")/../.." && pwd)
export OPENBLAS_NUM_THREADS=1 TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1
export PYTHIA8DATA=$BASE/p8310/share/Pythia8/xmldoc LD_LIBRARY_PATH=$BASE/lib:$LD_LIBRARY_PATH
cd "$top"
exec python -u manuscript/audit/check_generator.py
