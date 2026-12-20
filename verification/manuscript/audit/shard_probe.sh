#!/bin/bash
# Diagnose formats without changing generator seed, event ordering, or cuts.
set -euo pipefail
export TMPDIR=/dev/shm LD_LIBRARY_PATH="$BASE/lib:$LD_LIBRARY_PATH" PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc"
ulimit -c 0
/usr/bin/python3 - "$BASE" <<'PY'
from pathlib import Path
import sys,os,hashlib,tempfile,subprocess,math
from collections import Counter
base=Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="ls112_format_",dir="/dev/shm") as tmp:
 p=Path(tmp)
 data=p/'sample.hepmc'
 with (p/'gen.log').open('wb') as fd:
  subprocess.run([base/'generator','monash','12','12000423',data,'180','window',p/'truth.txt'],env=dict(os.environ,LD_PRELOAD=str(base/'lib/libpythia8.so')),stdout=fd,stderr=subprocess.STDOUT,check=True)
 raw=data.read_bytes()
 print("Probe",len(raw),hashlib.sha256(raw).hexdigest())
 fifo=p/'probe.fifo'
 os.mkfifo(fifo)
 with (p/'stream.log').open('wb') as fd:
  proc=subprocess.Popen([base/'generator','monash','12','12000423',fifo,'180','window',p/'stream.txt'],env=dict(os.environ,LD_PRELOAD=str(base/'lib/libpythia8.so')),stdout=fd,stderr=subprocess.STDOUT)
  other=fifo.read_bytes()
  rc=proc.wait()
 assert rc==0
 print('raw-vs-pipe',len(other),hashlib.sha256(other).hexdigest(),raw==other)
 if raw!=other:
  for ii,(a,b) in enumerate(zip(raw,other)):
   if a!=b:
    print('offset',ii,repr(raw[ii-35:ii+75]),repr(other[ii-35:ii+75]));break
 print((p/'truth.txt').read_text().splitlines()[4])
 for j,v in enumerate(raw.split(b'\nE ')[1:]):
  lines=v.splitlines()
  pt=[z for z in lines if z.startswith(b'P ')]
  print('event',j,'particles',len(pt),'columns',Counter(len(q.split()) for q in pt), 'longest',max(map(len,lines)))
  for q in pt:
   a=q.split()
   try:
    assert len(a)==13+2*int(a[12])
    assert all(math.isfinite(float(x)) for x in a[1:])
    assert all(abs(int(a[i]))<2147483648 for i in [1,2,8,11])
    assert all(abs(float(x))>=1.e-307 or float(x)==0 for x in a[3:8])
   except Exception: print("unusual particle",q[:340])
 for i in (22000423,32000423):
  card=p/'card.tcl'
  card.write_text('set RandomSeed %d\n\n'%i+(base/'original/simulation/run2_cms/card_cms_prod.tcl').read_text())
  j=subprocess.run([base/'reader',card,p/(str(i)+'.root'),data],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=p)
  msg=j.stdout.decode(errors='replace')
  print("reader",i,j.returncode,msg[msg.find('** INFO: initializing module  TreeWriter'):][:460])
  j=subprocess.run([base/'reader',card,p/(str(i)+'pipe.root'),'-'],input=raw,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=p)
  msg=j.stdout.decode(errors='replace')
  print("reader stdin",i,j.returncode,msg[msg.find('** INFO: initializing module  TreeWriter'):][:640])
PY
if [[ -n "$DEL" && -e "$DEL/classes/DelphesHepMC2Reader.cc" ]];then
 grep -n -B8 'invalid particle format' "$DEL/classes/DelphesHepMC2Reader.cc"
 grep -n -E 'Read(Line|Block)|stdin|fgets|buffer' "$DEL/classes/DelphesHepMC2Reader.cc" | head -15
fi
