"""Verify restricted second recovery. Only hashes and cell-count metadata are exported."""
from lab import *
from stage_b_evidence import splitmix,seeds
import lzma,struct,io,gzip,collections
d=out/'07';dest=root/'sealed'/'MB'
def location():
    status=load(dest/'transfer.json')
    assert status['stage']=='received'
    return Path(os.environ.get('LS_LIB_STORE','secondary/sealed'))/status['key']
def review():
    path=location();repo=[]
    for z in load(path/'inventory.json'):
        f=Path(z['name'])
        if 'sha256' not in z:
            repo.append(dict(name=f.name,available=False,reason='transfer limit' if 'oversize' in z else 'missing'))
            continue
        p=path/(f.name+'.xz')
        h=hashlib.sha256();size=0
        with lzma.open(p) as stream:
            for a in iter(lambda:stream.read(1024**2),b''):h.update(a);size+=len(a)
        assert size==z['size'] and h.hexdigest()==z['sha256']
        info=dict(name=f.name,available=True,size=size,sha256=h.hexdigest(),xz_sha256=sha(p))
        if (old/f).is_file():
            info['matches_earlier_copy']=int(sha(old/f)==h.hexdigest())
            assert info['matches_earlier_copy']==1
        repo.append(info)
    table(d/'library_inputs.csv',repo)
    return path
def extract(src):
    mbrows=read(d/'minbias.csv')
    assert len(mbrows)==40
    catalog=[];hashes=collections.Counter();diff=0;zero=0
    with lzma.open(src) as f, gzip.GzipFile(filename=str(d/'library_index.csv.gz'),mode='wb',mtime=0) as compressed,io.TextIOWrapper(compressed,encoding='utf-8',newline='') as tf:
        writer=csv.writer(tf);writer.writerow('record position nbytes sha256 shard ordinal gen_seed seed_base word1 word2 track_seed nE nH nEchs nHchs'.split())
        for j,x in enumerate(mbrows):
            assert int(x['shard'])==j
            hh=hashlib.sha256();counts=[];start=f.tell()
            for i in range(500):
                begin=f.tell();raw=[];vectors=[];num=[]
                for cap in [108000,4896,108000,4896]:
                    a=f.read(4);n=struct.unpack('<I',a)[0]
                    assert n<=cap
                    b=f.read(n*8);assert len(b)==n*8
                    mat=np.frombuffer(b,dtype=np.dtype([('id','<i4'),('e','<f4')]))
                    ids=mat['id'];en=mat['e']
                    assert np.all((ids>=0)&(ids<cap)) and np.all(np.isfinite(en)&(en>0))
                    assert len(np.unique(ids))==n
                    vectors.append(mat);raw.extend([a,b]);num.append(n)
                for k in [0,1]:
                    # The CHS stream preserves the ordering of retained raw cells.
                    r,v=vectors[k],vectors[k+2]
                    ix=np.argsort(r['id'])
                    loc=np.searchsorted(r['id'][ix],v['id'])
                    assert np.all(loc<len(r))
                    rr=r[ix[loc]]
                    assert np.array_equal(rr['id'],v['id']) and np.all(v['e']<=rr['e'])
                    assert np.all(np.diff(ix[loc])>0)
                block=b''.join(raw)
                if num[0]+num[1]==0:zero+=1
                assert len(block)==f.tell()-begin
                hh.update(block)
                sig=hashlib.sha256(block).hexdigest();hashes[sig]+=1
                base_seed=int(x['shower_base']);a,b,_=seeds(base_seed,i+1)
                tr=splitmix(base_seed^(i+1))
                writer.writerow([500*j+i,begin,len(block),sig,j,i,x['gen'],base_seed,a,b,tr,*num]);counts.append(num)
            catalog.append(dict(shard=j,bytes=f.tell()-start,sha256=hh.hexdigest(),**{k:np.mean(np.array(counts)[:,a]) for a,k in enumerate(['nE','nH','nEchs','nHchs'])}))
        assert not f.read(1) and f.tell()==348304272
    table(d/'mb_segment_hashes.csv',catalog)
    summary=dict(bytes=348304272,rows=sum(hashes.values()),segments=len(catalog),distinct_records=len(hashes),
                repeated_records=sum(count-1 for count in hashes.values()),empty_raw=zero,
                counts={k:float(np.mean([q[k] for q in catalog])) for k in ['nE','nH','nEchs','nHchs']},
                record_order='mb_000 through mb_039, 500 each, from numerical worker suffix, merge glob and task 3701',
                merge_source_sha256='ceadb09839192c87c0c63091c670ea06a1dd4bef42d4212d4a9b28d9bb6203b8')
    emit(d/'library_summary.json',summary);print(summary)
if __name__=='__main__':
    path=review()
    print('private inputs verified',flush=True)
    extract(path/'mb_lib_20k.bin.xz')
