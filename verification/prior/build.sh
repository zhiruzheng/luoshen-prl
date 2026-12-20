#!/bin/bash
set -eo pipefail
mkdir -p lib regen
cp "$DEL/libDelphes.so" lib/
cp "$DEL"/tmp/classes/*rdict.pcm "$DEL"/tmp/modules/*rdict.pcm "$DEL"/tmp/external/ExRootAnalysis/*rdict.pcm lib/
cp p8310/lib/libHepMC.so.4.0.0 lib/libHepMC.so.4
cp p8310/lib/libpythia8.so lib/
export LD_LIBRARY_PATH="$PWD/lib:$LD_LIBRARY_PATH"
ldd lib/libpythia8.so | head
$CXX -O2 -std=c++17 -I"$PWD/p8310/include" annotated.cc -L"$PWD/lib" -lpythia8 -l:libHepMC.so.4 -ldl -o generator
$CXX -O2 $(root-config --cflags) -D_FILE_OFFSET_BITS=64 -DDROP_CGAL -I"$DEL" -I"$DEL/external" -I"$DEL/external/tcl" "$DEL"/readers/DelphesHepMC2.cpp -o reader -L"$PWD/lib" -lDelphes $(root-config --libs) -lEG
ls -l generator reader
