from lab import *
import tarfile,shutil
pack=root/'compute'/'downloads'
groot=root/'compute'/'g4'
selected=['g4.tgz','fj.tgz','fjet.tgz']
def unpack(k,drop=True):
 f=pack/k;manifest=root/'provenance'/('upstream_'+k+'.json')
 assert sha(f)==load(manifest)['sha256']
 with tarfile.open(f) as tf:
  for info in tf:
   if not info.isfile():continue
   tail=info.name.split('/',1)
   if drop and len(tail)<2:continue
   if drop and not tail[1].startswith(('lib64/libG4','include/Geant4','bin/geant4-config')):continue
   path=groot/(tail[1] if drop else info.name)
   if groot not in path.resolve().parents:raise ValueError('untrusted path')
   if path.exists() and path.stat().st_size==info.size:continue
   path.parent.mkdir(exist_ok=True,parents=True)
   with path.open("wb") as z:shutil.copyfileobj(tf.extractfile(info),z)
if __name__=='__main__':
 unpack('g4.tgz')
 print('installed archived binary headers and shared objects')
 if 'data' in sys.argv:
  for f in sorted(pack.glob('G4*.tgz')):
   if f.name.lower()=='g4.tgz' or 'emlow' in f.name.lower():continue
   unpack(f.name,False);print(f.name)
