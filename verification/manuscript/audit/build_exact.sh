#!/bin/bash
# Compile only the pieces needed for jet finding, N-subjettiness and Soft Drop.
set -euo pipefail
TOP=$(cd "$(dirname "$0")/../.." && pwd)
WORK=$TOP/compute
SRC=$TOP/manuscript/simulation/geant4_fullsim
mkdir -p "$WORK/bin"
export LD_LIBRARY_PATH="$WORK/bin:$WORK/g4/lib64:$BASE/lib:$LD_LIBRARY_PATH"
export TMPDIR=/dev/shm
T=$(mktemp -d "$TMPDIR/ls_build.XXXXXX")
cd "$T"
export CC=/usr/bin/gcc CXX=/usr/bin/g++
echo "compiler $($CXX -dumpversion)"
cp "$WORK/g4/lib64/libG4ptl.so.2.3.3" "$WORK/bin/libG4ptl.so.2"
if [[ ! -s "$WORK/bin/fj.tgz" ]];then
 tar -xzf "$WORK/downloads/fj.tgz"
 mkdir -p "$T/inst"
 cd fastjet-3.4.1
 ./configure --prefix="$T/inst" --disable-shared --enable-static --disable-auto-ptr --disable-allplugins CXXFLAGS='-O2 -g0 -fPIC -std=c++17' > configure.log
 make -C src -j2 > build.log
 make -C include install >> build.log
 make -C src install >> build.log
 make -C tools -j2 >> build.log
 make -C tools install >> build.log
 cp fastjet-config "$T/inst/bin-fastjet-config"
 echo "Built FastJet core"
 cd "$T"
 tar -xzf "$WORK/downloads/fjet.tgz"; cd fjcontrib-1.054
 ./configure --fastjet-config="$T/inst/bin-fastjet-config" --only=ConstituentSubtractor,Nsubjettiness,RecursiveTools CXXFLAGS="-O2 -g0 -fPIC -std=c++17" > config.log
 for sub in ConstituentSubtractor Nsubjettiness RecursiveTools; do
  make -C "$sub" -j2 install >> fjet.log
 done
 tar -C "$T/inst" -czf "$WORK/bin/fj.tgz" include lib
else
 mkdir -p "$T/inst"
 tar -C "$T/inst" -xzf "$WORK/bin/fj.tgz"
fi
echo "Bundled dependencies"
find "$T/inst/lib" -maxdepth 1 -name '*.a'
cd "$T"
tar -xzf "$WORK/downloads/g4.tgz" --strip-components 1 'Geant4-11.2.0-Linux/include'
libs=(-L"$WORK/g4/lib64" -L"$WORK/bin" -L"$BASE/lib" -lG4physicslists -lG4run -lG4event -lG4tracking -lG4processes -lG4digits_hits -lG4track -lG4particles -lG4geometry -lG4materials -lG4graphics_reps -lG4intercoms -lG4global -lG4clhep -l:libG4ptl.so.2 -l:libHepMC.so.4 -L"$T/inst/lib" -lNsubjettiness -lRecursiveTools -lConstituentSubtractor -lfastjettools -lfastjet -lpthread -lz -ldl)
input="$SRC/g4_cms_sim_v2.cc"
output='geant'
if [[ $# -ge 1 ]];then
 output="$1"
 if [[ "$1" == occupancy || "$1" == transport ]];then
   input="$T/occupancy.cc"
   /usr/bin/python3 "$TOP/manuscript/audit/instrument_g4.py" "$input"
   sha256sum "$input"
 else
   input="$TOP/manuscript/audit/$1.cc"
 fi
fi
echo "source $input"
$CXX -O2 -g0 -std=c++17 -I"$T/include/Geant4" -I"$BASE/p8310/include" -I"$T/inst/include" "$input" -o "$T/$output" "${libs[@]}"
cp "$T/$output" "$WORK/bin/$output"
ldd "$WORK/bin/$output"
if [[ ! -s "$WORK/bin/minbias" ]]; then
 $CXX -O2 -g0 -std=c++17 -I"$BASE/p8310/include" "$SRC/gen_minbias_hepmc.cc" -L"$BASE/lib" -lpythia8 -l:libHepMC.so.4 -ldl -o "$WORK/bin/minbias"
fi
echo "DONE"
