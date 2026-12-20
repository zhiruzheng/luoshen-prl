"""Acquire the named upstream tarballs into an isolated work tree, with streaming digests."""
from lab import *
import concurrent.futures,requests,time,shutil,tarfile
g='https://geant4-data.web.cern.ch/'
urls={
 'g4.tgz':g+'releases/lib4.11.2/Linux-g++11.3.1-Alma9.tar.gz',
 'fj.tgz':'https://www.fastjet.fr/repo/fastjet-3.4.1.tar.gz',
 'fjet.tgz':'https://www.fastjet.fr/contrib/downloads/fjcontrib-1.054.tar.gz',
 'emlow.tgz':g+'datasets/G4EMLOW.8.5.tar.gz'}
for f in ['G4PhotonEvaporation.5.7','G4RadioactiveDecay.5.6','G4PARTICLEXS.4.0','G4PII.1.3','G4SAIDDATA.2.0','G4ABLA.3.3','G4INCL.1.2','G4ENSDFSTATE.2.3']:
    urls[f+'.tgz']=g+'datasets/'+f+'.tar.gz'
def take(k):
    p=root/'compute'/'downloads'/k
    p.parent.mkdir(exist_ok=True,parents=True)
    meta=root/'provenance'/('upstream_'+k+'.json')
    if p.exists() and meta.exists():
        assert load(meta)['sha256']==sha(p)
        return
    tmp=p.with_suffix('.download')
    for i in range(3):
        try:
            with requests.get(urls[k],timeout=80,stream=True) as r:
                r.raise_for_status()
                if 'content-length' in r.headers and int(r.headers['content-length'])+115*1024**2>shutil.disk_usage(root).free:raise RuntimeError('headroom')
                with tmp.open('wb') as fp:
                    for block in r.iter_content(2**20):fp.write(block)
                if 'content-length' in r.headers and tmp.stat().st_size!=int(r.headers['content-length']):raise ValueError('short body')
            with tarfile.open(tmp,'r:gz') as tf:
                a=[t for t in tf if t.isfile()]
                if any(t.name.startswith('/') or '..' in Path(t.name).parts for t in a):raise ValueError('unsafe path')
            h=sha(tmp);tmp.replace(p)
            emit(meta,dict(retrieved=urls[k],sha256=h,bytes=p.stat().st_size,count=len(a),expanded=sum(t.size for t in a),sample=[a[j].name for j in range(min(4,len(a)))]))
            print(k,p.stat().st_size,len(a),sum(t.size for t in a),flush=True)
            return
        except (requests.RequestException,tarfile.TarError) as e:
            if i==2:raise
            print('retry',k,type(e).__name__,flush=True)
if __name__=='__main__':
    keys=['emlow.tgz'] if 'emlow' in sys.argv else [k for k in urls if k!='emlow.tgz']
    with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(take,keys))
