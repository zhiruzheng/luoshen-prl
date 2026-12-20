#!/bin/bash
set -euo pipefail
export LS_STUDY=truth
source "$(dirname "$0")/g4_env.sh"
cd "$TOP"
export PYTHONDONTWRITEBYTECODE=1
python -u manuscript/audit/mev_check.py
