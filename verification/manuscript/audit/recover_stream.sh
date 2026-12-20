#!/bin/bash
set -euo pipefail
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$BASE/lib:$LD_LIBRARY_PATH" PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc"
exec python -u "$(dirname "$0")/recover_stream.py" "$1"
