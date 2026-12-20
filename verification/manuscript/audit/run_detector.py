"""One finite Geant4 experiment. No remote access. The old library is read only for stock tests."""
from detector_util import *
from g4_jobs import jobs
import argparse,collections
extra=E/'transport'
extra.mkdir(exist_ok=True,parents=True)
def store_root(run_name,plan):
    # Purely a storage split. Each half contains the same planned role mix.
    if run_name=='tracking' and plan['i']>=320:return root/'compute'/'transport'/run_name
    return extra/run_name
def check_resources(where,reserve,reason):
    free=shutil.disk_usage(where).free
    if free<reserve*(1024**2):raise RuntimeError((reason,free))
def mb_shard(p):
    location,j=p
    with tempfile.TemporaryDirectory(dir=location,prefix=f'mb_{j:02}_') as src:
        w=Path(src);m=M[j]
        assert int(m['shard'])==j
        hepmc,g=generate(w,'mbg','minbias',500,int(m['gen']),mev=True)
        raw,n=make_mb(w,hepmc,500,m['shower_base'])
        packed=Path(str(raw)+'.occ')
        expected=read(out/'07'/'mb_segment_hashes.csv')[j]
        orig=iter(r for r in _library_index[j*500:j*500+500])
        count=match=empty=0
        digest=hashlib.sha256()
        with raw.open('rb') as f:
            for q in orig:
                z=[]
                for i in range(4):
                    h=f.read(4);n_hit=struct.unpack('<I',h)[0];cells=f.read(8*n_hit)
                    assert len(cells)==8*n_hit
                    z.extend([h,cells])
                s=b''.join(z);sha_=hashlib.sha256(s).hexdigest()
                match+=int(sha_==q['sha256']);empty+=int(len(s)==16);count+=1
                digest.update(s)
            assert not f.read(1) and count==500 and digest.hexdigest()==n['mb_sha']
        tagged=Path(location)/f'{j:02}.occ'
        assert not tagged.exists();packed.rename(tagged)
        return dict(shard=j,generated_sha=g['hepmc'],library_sha=n['mb_sha'],archived_sha=expected['sha256'],
            snapshot_sha=n['occ_sha'],same=int(expected['sha256']==n['mb_sha']),events=count,matches=match,empty=empty,
            gen_wall=g['wall'],gen_cpu=g['usr']+g['sys'],timing_wall=n['wall'],timing_cpu=n['usr']+n['sys'],peak_kb=n['maxrss_kb'],bytes=n['bytes'])
def build_library(tmp,workers,nparts):
    global _library_index
    with gzip.open(out/'07'/'library_index.csv.gz','rt') as f:_library_index=list(csv.DictReader(f))
    tm=time.monotonic()
    logs=[];f=tmp/'mixed.occ'
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(mb_shard,[(tmp,j) for j in range(nparts)]):
            print('library',r['shard'],r['matches'],'of',r['events'],'rss kiB',r['peak_kb'],'sec',round(r['timing_wall'],2),'elapsed',int(time.monotonic()-tm),flush=True)
            logs.append(r)
    # Concatenate without ever holding a second full library in RAM.
    # The per-job pieces live only in this tempfile tree. Their digests remain in the ledger.
    with f.open('xb') as stream:
        for j,r in enumerate(logs):
            part=tmp/f'{j:02}.occ'
            assert sha(part)==r['snapshot_sha'] and tmp.resolve() in part.resolve().parents
            with part.open('rb') as sub:shutil.copyfileobj(sub,stream,1024**2)
            part.unlink()
    delta=time.monotonic()-tm
    mark=dict(seconds=delta,n=nparts*500,nparts=nparts,library_sha=sha(f),bytes=f.stat().st_size,workers=workers,matched=sum(r['matches'] for r in logs),
              matched_full_shards=sum(r['same'] for r in logs),timed_cpu=sum(r['timing_cpu']+r['gen_cpu'] for r in logs))
    print('library complete',mark,flush=True)
    table(dest/f'minbias_{nparts}_segments.csv',logs)
    emit(dest/f'minbias_{nparts}.json',mark)
    return f,mark
def digest_input(source,f,n):
    # Store one digest per HepMC event (including unselected events).
    body=source.read_bytes().split(b'HepMC::IO_GenEvent-END_EVENT_LISTING')[0].split(b'\nE ')[1:]
    assert len(body)==n
    with f.open('xb') as stream:
        for r in body:stream.write(hashlib.sha256(b'E '+r.rstrip(b'\n')+b'\n').digest())
def case(p):
    plan,lib,version,run_name=p
    path=store_root(run_name,plan)
    path.mkdir(exist_ok=True,parents=True)
    name=plan['name'];fp=path/(name+'.tar.xz');mark=path/(name+'.json')
    if mark.is_file():
        prior=load(mark)
        assert prior['plan']==plan and prior['version']==version and prior['sha']==sha(fp)
        return prior
    if fp.exists():raise ValueError('Unsealed job result, do not overwrite: '+name)
    check_resources(path,64,'secondary disk reserve')
    start=time.time()
    with tempfile.TemporaryDirectory(dir=lib.parent,prefix=name+'_') as scratch:
        w=Path(scratch)
        hepmc,g=generate(w,'truth','monash',plan['generate'],plan['gen'])
        digest_input(hepmc,w/'event.sha',plan['generate'])
        mode='pair_pu' if plan['draws']==2 else 'single_pu'
        option={'pilot':'pilot','single':'aux'}.get(plan['arm'],'stress')
        obs,n=detector(w,'obs','transport',mode,hepmc,lib,plan['generate'],plan['shower'],126.4436,option,plan['keep'])
        assert n['accepted']==plan['keep'] and n['calls']==plan['draws']*plan['keep']
        assert n['calo_checks']>0
        valid=read_tsv(obs)
        views=read_tsv(str(obs)+'.views')
        first=[z for z in views if all(z[k]==v for k,v in [('model','0'),('mu','200'),('shower','1'),('overlay','1')])]
        assert len(first)==plan['keep'] and len(views)==len({tuple(k[h] for h in ['event','mu','shower','overlay','model']) for k in views})
        assert all(valid[int(z['event'])]['g_has']=='1' for z in first)
        assert all(float(valid[int(z['event'])]['g_pt'])>=150. for z in first)
        assert min(int(z['hs_loss'])+int(z['pu_loss']) for z in views)>=0
        files=['obs.tsv','obs.tsv.views','obs.tsv.draws','event.sha']
        hashes={x:sha(w/x) for x in files}
        tmpmark=fp.with_suffix('.partial')
        with lzma.open(tmpmark,'xb',preset=1) as f,tarfile.open(fileobj=f,mode='w|') as t:
            for filename in files:
                contents=(w/filename).read_bytes()
                h=tarfile.TarInfo(filename);h.size=len(contents);h.mode=0o600
                t.addfile(h,io.BytesIO(contents))
        tmpmark.rename(fp)
        info=dict(plan=plan,version=version,gen=g,det=n,sha=sha(fp),bytes=fp.stat().st_size,component_hashes=hashes,nviews=len(views),elapsed=time.time()-start,
                  storage='secondary' if path.parent==extra else 'local')
        emit(mark,info)
        print('DONE',name,n['calls'],round(n['g4_s'],2),round(n['event_wall'],2),n['maxrss_kb'],info['bytes'],flush=True)
        return info
def campaign(tmp,lib,m,workers,levels,run_name):
    assert m['n']==20000
    start=time.time()
    path=extra/run_name;path.mkdir(exist_ok=True)
    version=':'.join([sha(BIN/k) for k in ('transport','minbias')]+[sha(inputs/'generator'),m['library_sha'],sha(code/'g4_jobs.py')])
    plans=jobs()
    assert len(plans)==640
    for q in plans:
        assert q['keep']==50
    # Build up complete prefixes. Faster workers take the next fixed task.
    for end in [1,2,4,8]:
        if end>levels:break
        lo=0 if end==1 else (end//2)*80
        todo=plans[lo:end*80]
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            records=list(pool.map(case,[(q,lib,version,run_name) for q in todo]))
        assert len(records)==len(todo)
        check=wall([v[k] for v in records for k in ['gen','det']])
        print('PREFIX',end,'of 8',check,'wall',round(time.time()-start,2),flush=True)
        emit(dest/f'{run_name}_tier_{end}.json',dict(level=end,workers=workers,seconds_since_start=time.time()-start,start=lo,stop=end*80,
            binary=sha(BIN/'transport'),library_sha=m['library_sha'],version=version,**check))
def test_speed(lib,workers):
    tasks=[]
    for j in range(workers):
        tasks.append(dict(i=800+j,unit=-1,arm='double',name=f'benchmark_{j}',gen=45050001+17*j,
                         shower=95050001+10007*j,generate=12,keep=6,draws=2))
    version=sha(BIN/'transport')+sha(lib)
    tag='calibrate_'+str(workers)+'_'+version[:8]
    path=extra/tag;path.mkdir(exist_ok=True)
    t=time.time()
    with concurrent.futures.ThreadPoolExecutor(workers) as pp:
        results=list(pp.map(case,[(q,lib,version,tag) for q in tasks]))
    elapsed=time.time()-t
    z=wall([v[k] for v in results for k in ['gen','det']])
    z.update(wall_s=elapsed,workers=workers,peak_kb=max(r['det']['maxrss_kb'] for r in results),estimated_h_at_full=elapsed*46000/z['hard_calls']/3600)
    emit(dest/f'{tag}.json',z)
    print('BENCH',z,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['validate','archive','speed','produce'])
    ap.add_argument('--workers',type=int,default=6);ap.add_argument('--mb-workers',type=int,default=4)
    ap.add_argument('--tier',type=int,choices=[1,2,4,8],default=8)
    args=ap.parse_args()
    if args.mode=='validate':
        validate()
    elif args.mode=='archive':
        validate();archive_replay()
    else:
        validate()
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='fresh_lib_') as t:
            temp=Path(t)
            lib,meta=build_library(temp,args.mb_workers,40 if args.mode=='produce' else 2)
            if args.mode=='speed':test_speed(lib,args.workers)
            else:campaign(temp,lib,meta,args.workers,args.tier,'tracking')
