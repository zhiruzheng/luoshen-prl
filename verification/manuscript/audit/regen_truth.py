"""Re-execute the historical PYTHIA commands. No transport, no overlay and no private logs."""
import sys,os,hashlib,concurrent.futures,tempfile,json,csv,time,subprocess,gzip
from pathlib import Path
TOP=Path(os.environ['TOP']);BASE=Path(os.environ['BASE'])
G4=TOP/'compute/bin/occupancy'
dest=TOP/'evidence/07/truth_replay'
dest.mkdir(exist_ok=True,parents=True)
inputs=TOP/'evidence/07/shards.csv'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(r):
    b,i=int(r['batch']),int(r['shard'])
    label=f'b{b}_{i:03}'
    mark=dest/(label+'.json');cap=dest/(label+'.tsv.gz')
    gseed=r['gen_seed'];gen=r['generator'].lower();n=int(r['n_raw'])
    fingerprint=[sha(Path(__file__)),sha(G4),sha(BASE/'generator'),sha(BASE/'lib/libpythia8.so'),r['tsv_sha']]
    if mark.exists():
        a=json.loads(mark.read_bytes())
        assert a['fingerprint']==fingerprint and sha(cap)==a['hash']
        return label
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='ls_truth_') as d:
        td=Path(d);tm=time.monotonic()
        def execute(tag,cmd,env):
            with (td/tag).open('w') as f:
                z=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=d,env=env)
            txt=(td/tag).read_text(errors='ignore')
            if z.returncode:
                raise RuntimeError((label,tag,z.returncode,txt[-650:]))
            return txt
        q=execute('gen',[BASE/'generator',gen,str(n),gseed,'in.hepmc','default','default','truth.txt'],
                dict(os.environ,LD_PRELOAD=str(BASE/'lib/libpythia8.so')))
        audit=next(l.split()[1:] for l in q.splitlines() if l.startswith('AUDIT '))
        assert float(audit[0])==8.31
        assert float(audit[1])==(210 if b==4 else 180)
        z=execute('read',[G4,r['mode'],'in.hepmc','NONE','rows.tsv',str(n),r['detector_base'],'126.4436','1.0'],os.environ)
        assert f'events={n} g4_calls=0' in z
        a=(td/'rows.tsv').read_bytes().splitlines()
        assert len(a)==n+1 and len(a[0].split())==16
        p=(td/'in.hepmc').read_bytes()
        # Digest each serialized E block independent of the file header and trailer.
        bodies=p.split(b'HepMC::IO_GenEvent-END_EVENT_LISTING')[0].split(b'\nE ')[1:]
        assert len(bodies)==n
        with gzip.GzipFile(filename=str(cap),mode='wb',mtime=0) as fd:
            fd.write(a[0]+b'\treplay_hepmc_event_sha256\n')
            for text,event in zip(a[1:],bodies):
                fd.write(text+b'\t'+hashlib.sha256(b'E '+event.rstrip(b'\n')+b'\n').hexdigest().encode()+b'\n')
        info=dict(batch=b,shard=i,gen=gen,seed=int(gseed),n=n,settings=audit,hepmc=hashlib.sha256(p).hexdigest(),generator_truth=sha(td/'truth.txt'),
             hash=sha(cap),fingerprint=fingerprint,seconds=time.monotonic()-tm)
        mark.write_text(json.dumps(info)+'\n')
    return label
if __name__=='__main__':
    with inputs.open() as fp:a=[r for r in csv.DictReader(fp) if int(r['batch'])!=2]
    assert len(a)==420 and sum(int(r['n_raw']) for r in a)==52000
    a=sorted(a,key=lambda r:(int(r['shard']),int(r['batch'])))
    if 'smoke' in sys.argv:a=a[:4]
    with concurrent.futures.ThreadPoolExecutor(int(sys.argv[1])) as p:
        for j,res in enumerate(p.map(run,a)):
            if j%20==19 or j<4:print(j+1,res,flush=True)
    print('complete',len(a),flush=True)
