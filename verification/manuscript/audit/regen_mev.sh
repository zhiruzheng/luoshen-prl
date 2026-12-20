#!/bin/bash
set -euo pipefail
export LS_STUDY=truth
source "$(dirname "$0")/g4_env.sh"
cd "$TOP"
/usr/bin/python3 -u manuscript/audit/regenerate_mev.py "$@"
