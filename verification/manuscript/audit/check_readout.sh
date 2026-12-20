#!/bin/bash
set -eo pipefail
TOP=$(cd "$(dirname "$0")/../.." && pwd)
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$BASE/lib:$LD_LIBRARY_PATH PYTHIA8DATA=$BASE/p8310/share/Pythia8/xmldoc
exec python -u "$TOP/manuscript/audit/check_readout.py" "$@"
