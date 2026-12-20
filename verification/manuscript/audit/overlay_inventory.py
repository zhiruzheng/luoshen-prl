"""Reconstruct library draws under the recorded worker seeds and local libstdc++."""
from lab import *
import tempfile,subprocess,gzip,collections,io,struct
d=out/'07'
def readgz(p):
    with gzip.open(p,'rt') as f:yield from csv.DictReader(f)
def inventory():
    meta=list(readgz(d/'library_index.csv.gz'))
    assert len(meta)==20000
    empty={int(a['record']) for a in meta if int(a['nE'])+int(a['nH'])==0}
    assert len(empty)==1794
    mb_words={(a['word1'],a['word2']) for a in meta}
    mb_tracks={a['track_seed'] for a in meta}
    assert len(mb_words)==len(mb_tracks)==20000
    del meta
    bins=[40,140,200]
    flags=collections.Counter()
    for a in readgz(d/'row_lineage.csv.gz'):
        for k in [1,2]:
            if not a[f'track{k}']:continue
            flags['mb_pair_repeats']+=int((a[f'shower{k}a'],a[f'shower{k}b']) in mb_words)
            flags['mb_track_repeats']+=int(a[f'track{k}'] in mb_tracks)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='draw_') as td:
        tmp=Path(td)
        exe=tmp/'counter'
        subprocess.run(['g++','-std=c++17','-O2',code/'draw_keys.cc','-o',exe],check=True)
        with (tmp/'seeds.txt').open('w') as f:
            for a in readgz(d/'row_lineage.csv.gz'):
                for mu in bins:
                    for k in [1,2]:
                        s=a[f'pu{mu}_{k}']
                        if s:f.write(f'{int(s)&0xffffffff} {int(s)>>32} {mu}\n')
        record={};agg=collections.defaultdict(collections.Counter);use=np.zeros((3,20000),np.int64)
        reps=collections.defaultdict(int);hits=collections.defaultdict(int)
        version=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()
        with (tmp/'seeds.txt').open() as stream,subprocess.Popen([exe],stdout=subprocess.PIPE,stdin=stream) as child:
            for a in readgz(d/'row_lineage.csv.gz'):
                b,j,uid,e=int(a['batch']),int(a['shard']),int(a['uid']),int(a['ev_id'])
                for m,mu in enumerate(bins):
                    previous=None
                    for k in [1,2]:
                        if not a[f'pu{mu}_{k}']:continue
                        key=(b,j,mu,k)
                        if key not in record:record[key]=hashlib.sha256()
                        nbytes=child.stdout.read(4);n=struct.unpack('<I',nbytes)[0]
                        raw=child.stdout.read(n*4)
                        record[key].update(nbytes+raw)
                        values=np.frombuffer(raw,dtype='<u4')
                        assert len(values)==n and np.all((values>>8)<20000) and np.all((values&255)<72)
                        ids=values>>8
                        np.add.at(use[m],ids,1)
                        slots=ids.tolist()
                        slotset=set(slots);rotset=set(values.tolist())
                        extra=n-len(slotset)
                        for g in [(b,mu,'raw')]+([(b,mu,'retained')] if int(a['cache_row'])>=0 else []):
                            z=agg[g];z['draw_vectors']+=1;z['interactions']+=n
                            z['empty']+=sum(v in empty for v in slots)
                            z['reuse_inside']+=extra;z['reuse_inside_rot']+=n-len(rotset)
                            z['vectors_repeated']+=int(extra>0)
                            if k==2:
                                z['pair_n']+=1
                                z['same_slot_any']+=int(not slotset.isdisjoint(previous[0]))
                                z['same_rot_any']+=int(not rotset.isdisjoint(previous[1]))
                                z['identical_vectors']+=int(raw==previous[2])
                        idx=e*17+m*3+k
                        if idx in (2*e+1,2*e+2):
                            flags[f'same_event_common_input_mu{mu}']+=1
                        previous=(slotset,rotset,raw)
            assert not child.stdout.read() and child.wait()==0
        assert len(record)==3*(420*2+100)
        table(d/'overlay_draw_hashes.csv',[dict(batch=b,shard=j,mu=mu,draw=k,SHA256=v.hexdigest()) for (b,j,mu,k),v in record.items()])
        rows=[]
        for (b,mu,label),z in agg.items():
            rows.append(dict(batch=b,mu=mu,sample=label,**dict(z),
                mean_n=z['interactions']/z['draw_vectors'],mean_nonempty=(z['interactions']-z['empty'])/z['draw_vectors'],
                share_duplicated=z['vectors_repeated']/z['draw_vectors'],share_crossing=z['same_slot_any']/z['pair_n'] if z['pair_n'] else None,
                share_rotation_crossing=z['same_rot_any']/z['pair_n'] if z['pair_n'] else None))
        table(d/'overlay_stats.csv',rows)
        table(d/'overlay_reuse.csv',[dict(library_index=i,empty=int(i in empty),**{'mu'+str(mu):use[m,i] for m,mu in enumerate(bins)}) for i in range(20000)])
        report=dict(flags=flags,compiler=version,instances=int(use.sum()),empty=int(use[:,list(empty)].sum()),
            source_sha=sha(code/'draw_keys.cc'),rows=sum(x['draw_vectors'] for x in rows if x['sample']=='raw'),
            identical_pairs=sum(x.get('identical_vectors',0) for x in rows if x['sample']=='raw'))
        assert report['rows']==312000
        emit(d/'overlay_summary.json',report);print(report)
        print(next(r for r in rows if r['sample']=='retained' and r['batch']==1 and r['mu']==200))
if __name__=='__main__':inventory()
