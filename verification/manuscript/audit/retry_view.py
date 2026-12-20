"""FIFO-isolated replay of one or both views of r11_180_sim_04. No input overrides."""
from run_delphes import *
import re
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
row=(PL/'independent.jobs').read_text().strip().splitlines()[422]
name,mode,ns,gs,one,cut,win,two,kind=row.split()
assert name=='r11_180_sim_04' and int(ns)==3000 and int(gs)==12000423
expected='bff321ad3c31875238f2b14396accedf45508bbba30b67091e8cbec6f722e38e'
folder=DATA/'recovery';folder.mkdir(exist_ok=True)
if '--verify' in sys.argv:
    folder=folder/'confirmation'
    folder.mkdir(exist_ok=True)
d=DATA/kind
def work(i,s):
    md=folder/f'{name}_read{i}.json';path=folder/f'{name}_read{i}.npz'
    if md.is_file():
        doc=json.loads(md.read_bytes());assert doc['features']==sha(path) and doc['source']==expected
        return doc
    assert not path.exists()
    clock=time.perf_counter()
    control='--profile' in sys.argv
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='ls112_format_' if control else 'ls112_one_') as temp:
        t=Path(temp)
        card=t/('r%d.tcl'%i)
        rootfile=t/('r%d.root'%i)
        if control:
            card=t/'card.tcl'
            rootfile=t/(str(s)+'pipe.root')
        card.write_text('set RandomSeed '+s+'\n\n'+(BASE/'original/simulation/run2_cms/card_cms_prod.tcl').read_text())
        os.mkfifo(t/'input')
        a=hashlib.sha256();n=0;broken=None
        prefix=[];skip=0
        if '--split-input' in sys.argv:
            # Standard Delphes multi-file input. Use a seekable 12-event
            # prefix and stdin for the remaining 2988, in ONE reader process.
            # Verify every byte of the prefix up to the final trailer.
            first=t/'events.hepmc'
            with (t/'head.log').open('wb') as f:
                subprocess.run([BASE/'generator',mode,'12',gs,first,cut,win,t/'head_truth'],
                     env=dict(os.environ,LD_PRELOAD=str(BASE/'lib/libpythia8.so')),stdout=f,stderr=subprocess.STDOUT,cwd=t,check=True)
            start=first.read_bytes()
            assert hashlib.sha256(start).hexdigest()=='0558777bc30f3ffeda4572e2dbc945ac01a494e34953a4d3619c5164f50d77fc'
            head=start[:start.index(b'\nE ')+1]
            body=start[:start.index(b'HepMC::IO_GenEvent-END_EVENT_LISTING')].rstrip(b'\n')+b'\n'
            skip=len(body);prefix=[first]
        with (t/'read.log').open('wb') as logfile, (t/'generator.log').open('wb') as outg:
            reader=subprocess.Popen([BASE/'reader',card,rootfile,*prefix,'-'],stdin=subprocess.PIPE,stdout=logfile,stderr=subprocess.STDOUT,cwd=t)
            gen=subprocess.Popen([BASE/'generator',mode,ns,gs,t/'input',cut,win,t/'truth'],env=dict(os.environ,LD_PRELOAD=str(BASE/'lib/libpythia8.so')),stdout=outg,stderr=subprocess.STDOUT,cwd=t)
            with (t/'input').open('rb') as stream:
                if prefix:
                    initial=stream.read(skip)
                    assert initial==body
                    n+=skip;a.update(initial)
                    reader.stdin.write(head)
                for chunk in iter(lambda:stream.read(524288),b''):
                    n+=len(chunk);a.update(chunk)
                    if broken is None:
                        try:reader.stdin.write(chunk)
                        except BrokenPipeError:broken=n
            try:reader.stdin.close()
            except BrokenPipeError:broken=n
            rc=reader.wait();grc=gen.wait()
        msg=(t/'read.log').read_text(errors='replace')
        lines=msg.splitlines()
        print('view',i,'generator',grc,n,a.hexdigest(),'matches',a.hexdigest()==expected,'reader',rc,'pipe closed',broken,flush=True)
        if rc:
            hits=[j for j,q in enumerate(lines) if any(k.lower() in q.lower() for k in ('***','segmentation','signal','abort','exception','terminate','fatal','invalid'))]
            v=hits[0] if hits else max(0,len(lines)-30)
            print('\n'.join(lines[max(0,v-6):v+21]),flush=True)
        assert grc==0 and a.hexdigest()==expected
        if rc:return None
        info=next(a for a in (t/'generator.log').read_text(errors='replace').splitlines() if a.startswith('AUDIT ')).split()
        assert float(info[1])==8.31 and list(map(float,info[2:]))==[180.,66.,116.]
        truth=np.loadtxt(t/'truth')
        assert len(truth)==3000 and (truth[:,0]==np.arange(3000)).all()
        subprocess.run([C/'skim',rootfile,t/'skim','GenJet','Jet'],cwd=t,check=True)
        z=np.fromfile(t/'skim',np.float32).reshape(3000,2,9)
        assert np.isfinite(z).all()
        with path.open('xb') as fd:np.savez_compressed(fd,z=z,ptHat=truth[:,1].astype('f4'))
        note=dict(features=sha(path),view=i,seed=int(s),source=expected,truth=sha(t/'truth'),root=sha(rootfile),card=sha(card),prefix_n=12 if prefix else 0,
                  filenames='format' if control else 'regular',
                  reader=sha(BASE/'reader'),labels=info[1:],wall=time.perf_counter()-clock)
        with md.open('x') as fd:fd.write(json.dumps(note,sort_keys=True)+'\n')
        return note
def join(records):
    views=[]
    for i,rec in enumerate(records):
        with np.load(folder/f'{name}_read{i}.npz') as f:views.append(dict(f))
    v,w=views;z=v['z'];y=w['z']
    assert np.array_equal(z[:,0],y[:,0]) and np.array_equal(v['ptHat'],w['ptHat'])
    assert records[0]['truth']==records[1]['truth'] and records[0]['labels']==records[1]['labels']
    obs=dict(X=z[:,0,1:7],Y=z[:,1,1:7],has=z[:,:,0].astype(bool),ptHat=v['ptHat'],Y2=y[:,1,1:7],has2=y[:,1,0].astype(bool))
    dest=d/(name+'.npz');meta=d/(name+'.json')
    if dest.exists() and meta.exists():
        with np.load(dest) as f:
            assert all(np.array_equal(f[k],a) for k,a in obs.items())
        check=json.loads(meta.read_bytes())
        assert check['command']==row and check['features']==sha(dest) and check['hepmc_sha256']==expected
        assert check['card_hashes']==[q['card'] for q in records]
        print('existing results identical',check['features'],check['kept'],flush=True)
        return
    assert not meta.exists() and not dest.exists()
    with dest.open('xb') as fd:np.savez_compressed(fd,**obs)
    with np.load(dest) as f:assert all(np.array_equal(f[k],a) for k,a in obs.items())
    r=records[0]
    note=dict(name=name,command=row,version=r['labels'][0],actual_cut=r['labels'][1:],n=3000,branches=['GenJet','Jet'],
            particles=r['truth'],hepmc_sha256=expected,card_hashes=[q['card'] for q in records],root_hashes=[q['root'] for q in records],
            gen=int(gs),detector=[int(one),int(two)],features=sha(dest),calls=6000,wall=sum(q['wall'] for q in records),
            kept=int((obs['has'].all(axis=1)&obs['has2']).sum()),n_invalid_qq=0,transport_input='isolated streams',stream_digest=expected)
    with meta.open('x') as fd:fd.write(json.dumps(note,sort_keys=True)+'\n')
    print('joined',name,note['kept'],flush=True)
if __name__=='__main__':
    records=[work(i,s) for i,s in enumerate([one,two])]
    if all(records):join(records)
    else:raise RuntimeError('Not all detector views completed')
