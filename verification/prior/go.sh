#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")";export BASE="$PWD" TMPDIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate cpg-root
export DEL="$HOME/.cache/icml_pair_20261210/delphes-3.5.1"
export PATH="$DEL:$PATH" LD_LIBRARY_PATH="$DEL:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" PYTHIA8DATA="$CONDA_PREFIX/share/Pythia8/xmldoc"
export ROOT_INCLUDE_PATH="$DEL:$DEL/external:$DEL/external/tcl:$CONDA_PREFIX/include"
export CXX=x86_64-conda-linux-gnu-g++
ulimit -c 0
exec "$@"
