# Supply BASE as the directory containing the verified PYTHIA/HepMC installation.
set -euo pipefail
TOP=$(cd "$(dirname "$0")/../.." && pwd)
W=$TOP/compute
export TOP W
export TMPDIR=/dev/shm
export PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc"
export LD_LIBRARY_PATH="$W/bin:$W/g4/lib64:$BASE/lib:$LD_LIBRARY_PATH"
export G4LEDATA=/dev/shm/ls112_emlow/G4EMLOW8.5
export G4LEVELGAMMADATA=$W/g4/PhotonEvaporation5.7
export G4RADIOACTIVEDATA=$W/g4/RadioactiveDecay5.6
export G4PARTICLEXSDATA=$W/g4/G4PARTICLEXS4.0
export G4PIIDATA=$W/g4/G4PII1.3
export G4SAIDXSDATA=$W/g4/G4SAIDDATA2.0
export G4ABLADATA=$W/g4/G4ABLA3.3
export G4INCLDATA=$W/g4/G4INCL1.2
export G4ENSDFSTATEDATA=$W/g4/G4ENSDFSTATE2.3
if [[ ! -f /dev/shm/ls112_emlow/.ready && "${LS_STUDY:-stock}" != "truth" ]];then
 mkdir -p /dev/shm/ls112_emlow
 test "$(md5sum "$W/downloads/emlow.tgz"|cut -c1-32)" = '146d0625d8d39f294056e1618271bc46'
 tar -xzf "$W/downloads/emlow.tgz" -C /dev/shm/ls112_emlow
 test -d "$G4LEDATA"
 touch /dev/shm/ls112_emlow/.ready
fi
ulimit -c 0
