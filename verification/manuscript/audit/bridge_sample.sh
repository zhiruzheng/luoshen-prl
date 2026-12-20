#!/bin/bash
set -euo pipefail
folder=$(cd "$(dirname "$0")" && pwd)
export LS_FRESH_LINUX="$(cd "$folder/../../compute" && pwd)/residual_sample"
exec bash "$folder/run_delphes.sh" bridge_check "$@"
