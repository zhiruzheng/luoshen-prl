#!/bin/bash
set -eo pipefail
dir=$(dirname "$0")
bash "$dir/run_delphes.sh" variation 2
bash "$dir/run_delphes.sh" independent 3
