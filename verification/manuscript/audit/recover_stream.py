"""Retry a specified nominal simulation shard through a seekable HepMC file.
No replacement of failed events, seeds or cards. The input checksum must match
a second, direct stream from the generator. No retained raw event records here.
"""
from run_delphes import *
import re
def reproduce(row):
    lab,mode,nn,seed,ds,cut,win,d2,kind=row.split()
    assert mode=='monash' and kind=='nominal' and d2!='0'
    dst=DATA/kind;n=int(nn);branches=['GenJet','Jet']
    dest=dst/(lab+'.npz');done=dst/(lab+'.json')
    if done.is_file():
        entry=json.loads(done.read_bytes());assert sha(dest)==entry['features'] and entry['command']==row
        print('verified existing',lab,flush=True);return
    assert not dest.exists()
    begin=time.time()
    with tempfile.TemporaryDirectory(prefix='ls112_file_',dir='/dev/shm') as scratch:
        td=Path(scratch);source=td/'events.hepmc'
        env=dict(os.environ,LD_PRELOAD=str(BASE/'lib/libpythia8.so'))
        def generate(where,tag):
            with (td/(tag+'.log')).open('wb') as f:
                subprocess.run([BASE/'generator',mode,nn,seed,where,cut,win,td/(tag+'.txt')],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=td,check=True)
        print('seekable input',lab,shutil.disk_usage(td).free,flush=True)
        generate(source,'truth')
        audit=next(a for a in (td/'truth.log').read_text(errors='replace').splitlines() if a.startswith('AUDIT ')).split()
        assert float(audit[1])==8.31 and float(audit[2])==float(cut) and tuple(map(float,audit[3:]))==(66.,116.)
        truth=np.loadtxt(td/'truth.txt');assert len(truth)==n and (truth[:,0]==np.arange(n)).all()
        digest=sha(source)
        print('full source',source.stat().st_size,digest,flush=True)
        fifo=td/'check.fifo';os.mkfifo(fifo)
        proc=subprocess.Popen(['sha256sum',fifo],stdout=subprocess.PIPE)
        try:
            generate(fifo,'parallel')
            digest2=proc.communicate()[0].split()[0].decode()
        finally:
            if proc.poll() is None:proc.terminate()
        print('same stream',digest==digest2,digest2,flush=True)
        assert proc.returncode==0 and digest2==digest and sha(td/'truth.txt')==sha(td/'parallel.txt')
        card=BASE/'original/simulation/run2_cms/card_cms_prod.tcl'
        arr=[];cfg=[];rootsha=[]
        for tag,det in [('r0',ds),('r1',d2)]:
            c=td/(tag+'.tcl');c.write_text('set RandomSeed '+det+'\n\n'+card.read_text())
            f=td/(tag+'.root');cfg.append(sha(c))
            job=subprocess.run([BASE/'reader',c,f,source],cwd=td,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            msg=job.stdout.decode(errors='replace');lines=msg.splitlines()
            bad=[i for i,q in enumerate(lines) if 'ERROR' in q or 'Error' in q or 'signal' in q or 'Segmentation' in q]
            if job.returncode or bad:
                b=bad[0] if bad else len(lines)-1
                print('file reader',tag,job.returncode,lines[max(0,b-3):b+4],flush=True)
                raise ValueError('file reader failure')
            rootsha.append(sha(f))
            subprocess.run([C/'skim',f,td/(tag+'.skim'),*branches],cwd=td,check=True)
            a=np.fromfile(td/(tag+'.skim'),np.float32).reshape(n,len(branches),9)
            assert np.isfinite(a).all()
            arr.append(a)
        v,z=arr;assert np.array_equal(v[:,0],z[:,0])
        obs=dict(X=v[:,0,1:7],Y=v[:,1,1:7],has=v[:,:,0].astype(bool),ptHat=truth[:,1].astype('f4'),
              Y2=z[:,1,1:7],has2=z[:,1,0].astype(bool))
        tmp=dest.with_suffix('.tmp.npz')
        with tmp.open('xb') as f:np.savez_compressed(f,**obs)
        with np.load(tmp) as a:
            assert all(np.array_equal(a[k],w) for k,w in obs.items())
        tmp.rename(dest)
        result=dict(name=lab,command=row,version=audit[1],actual_cut=audit[2:],n=n,branches=branches,
              particles=sha(td/'truth.txt'),hepmc_sha256=digest,card_hashes=cfg,root_hashes=rootsha,features=sha(dest),
              gen=int(seed),detector=list(map(int,[ds,d2])),calls=n*2,wall=time.time()-begin,
              kept=int(np.sum(obs['has'].all(axis=1)&obs['has2'])),n_invalid_qq=0,
              transport_input='seekable',stream_digest=digest2)
        with done.with_suffix('.tmp').open('x') as f:f.write(json.dumps(result,sort_keys=True)+'\n')
        done.with_suffix('.tmp').rename(done)
        print(lab,result['calls'],result['kept'],flush=True)
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    reproduce((PL/'independent.jobs').read_text().strip().splitlines()[int(sys.argv[1])])
