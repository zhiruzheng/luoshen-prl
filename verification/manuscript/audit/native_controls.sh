#!/bin/bash
# Finite one-time preflight. Preserve the stock simulation, test the intervention,
# then measure resource usage before selecting a production tier.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
echo '--- Native instrument check ---'
bash "$dir/run_detector.sh" validate
echo '--- Stock replay on recovered events ---'
bash "$dir/run_detector.sh" archive
echo '--- Fresh occupancy benchmark ---'
bash "$dir/run_detector.sh" speed --workers "$1" --mb-workers "$2"
