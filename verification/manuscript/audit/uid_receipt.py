"""Compact ordinal masks and independent verification of retained identifiers.
Use 'build' only on the restricted crosswalk. The default only needs NumPy
and the distributed masks, shard seeds and split digests.
"""
from lab import *
from stage_b_evidence import splitmix,seeds
from split_lineage import resolve
import gzip,collections,itertools,re
d=out/'07'
def codewords(S,i,rep):
    v=[]
    for k in [1,2]:
        if k>rep:v+=['']*3;continue
        a,b,_=seeds(S,2*i+k)
        v.extend([a,b,splitmix(S^splitmix(2*i+k+0x1111))])
    for j in range(3):
        for k in [1,2]:v.append(splitmix(S^splitmix(17*i+3*j+k)) if k<=rep else '')
    return list(map(str,v))
def make():
    rows=[]
    with gzip.open(d/'row_lineage.csv.gz','rt',encoding='utf8') as f:
        raw=csv.DictReader(f);fields=raw.fieldnames
        for (b,j),g in itertools.groupby(raw,lambda q:(int(q['batch']),int(q['shard']))):
            r=list(g)
            assert [int(a['ev_id']) for a in r]==list(range(len(r)))
            flags=[int(a['cache_row'])>=0 for a in r]
            packed=np.packbits(flags,bitorder='little').tobytes().hex()
            text=''.join(','.join([a['uid'],a['cache_row']]+[a[k] for k in fields[8:]])+'\n' for a in r)
            rows.append(dict(batch=b,shard=j,n=len(r),passed=sum(flags),packed_little=packed,
                             identity_and_seeds=hashlib.sha256(text.encode()).hexdigest()))
    assert len(rows)==520
    table(d/'ordinal_masks.csv',rows)
def verify():
    masks={(a['batch'],a['shard']):a for a in read(d/'ordinal_masks.csv')}
    assert len(masks)==520
    by=[[] for _ in range(6)]
    for r in read(d/'shards.csv'):
        key=r['batch'],r['shard'];mask=masks.pop(key);b,j=map(int,key)
        flags=np.unpackbits(np.frombuffer(bytes.fromhex(mask['packed_little']),dtype=np.uint8),bitorder='little')
        n=int(mask['n']);calls=int(r['g4_calls']);k=calls//n
        assert n==int(r['n_raw']) and calls==n*k and k in [1,2] and flags[n:].sum()==0
        assert flags.sum()==int(r['n_pass'])==int(mask['passed']) and len(by[b])==int(r['cache_first'])
        s=hashlib.sha256()
        for i in range(n):
            uid=b*1000000+j*1000+i
            row=len(by[b]) if flags[i] else -1
            if flags[i]:by[b].append(uid)
            extra=codewords(int(r['detector_base']),i,k)
            line=','.join([str(uid),str(row)]+extra)+'\n'
            s.update(line.encode())
        assert int(r['cache_stop'])==len(by[b]) and mask['identity_and_seeds']==s.hexdigest()
    assert len(masks)==0 and list(map(len,by))==[0,26497,8081,8329,4015,4184]
    by=list(map(lambda v:np.asarray(v,dtype=np.int64),by))
    print('All 520 ordinal masks reproduced, 62,000 identities and derived seed records, 51,106 cache assignments.',flush=True)
    record=lambda u:(int(u['table']),u['det'],int(u['mu']),int(u['trial']))
    baseidx={record(r):r for r in read(d/'G4_splits.csv')}
    assert len(baseidx)==1200
    check=0;UIDchecks=0
    for r in read(d/'splits_by_uid_both_versions.csv'):
        z=record(r);u=baseidx.pop(z)
        sd,nom,ref,targets,indices,h=resolve(*z,by)
        assert int(r['seed'])==sd==int(u['seed'])
        assert digest(by[1][:2000])==r['pilot'] and r['ref_r1']==digest(ref)
        for k,v in indices.items():assert digest(v)==u[k];check+=1
        for name,ix in targets.items():
            assert digest(ix[:h])==r[name+'_fit'] and digest(ix[h:])==r[name+'_cert'];UIDchecks+=2
            if z[0]==22:assert np.intersect1d(ref,ix).size==0
        for key,v in r.items():
            m=re.fullmatch(r'n(\d+)_(fit|cert)',key)
            if not m or not v:continue
            stop=int(m[1]);rows=nom[:stop//4] if m[2]=='fit' else nom[stop//4:stop]
            assert digest(rows)==v;UIDchecks+=1
    assert not baseidx and check==6000
    print('1,200 splits,',check,'index digests and',UIDchecks,'UID digests verified.',flush=True)
if __name__=='__main__':
    if 'build' in sys.argv:make()
    verify()
