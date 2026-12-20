#!/bin/bash
set -euo pipefail
export TMPDIR=/dev/shm
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python -u overlay_inventory.py
