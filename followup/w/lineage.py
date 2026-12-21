"""Make public lineage receipts from private event tables. No particle records exported."""
import argparse
import os,hashlib,json,csv,sys
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parent
repo=Path(os.environ.get('LS_SHIP',home.parents[1]))
archive=repo/'verification/evidence'
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as z:return list(csv.DictReader(z))
def save(path,a):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n')
        w.writeheader();w.writerows(a)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(a,dt='<i8'):return hashlib.sha256(np.ascontiguousarray(a,dtype=dt).tobytes()).hexdigest()
def readplans():
    a=[]
    for fn in ('extra','power'):
        for ln in (home/(fn+'.jobs')).read_text().splitlines():
            key,gen,n,x,y,cut,win,d2,sub=ln.split()
            assert d2=='0' and win=='window'
            a.append(dict(name=key,gen_type=gen,n=int(n),gen_seed=int(x),det_seed=int(y),cut=int(cut),folder=sub,command=ln))
    return a
def masks(p):
    with np.load(p,allow_pickle=False) as z: return np.flatnonzero(z['has'][:,0]&z['has'][:,1])
def main(private,save_to):
    save_to.mkdir(parents=True,exist_ok=True)
    a=readplans()
    existing=rows(archive/'03/blocks/shards.csv')
    used=set()
    for r in existing:
        used.update([int(r['gen']),*json.loads(r['detector'])])
    full=[];groups={}
    for r in a:
        k=r['name'];d=private/r['folder']
        p=d/(k+'.npz');meta=json.loads((d/(k+'.json')).read_bytes())
        assert r['command']==meta['command'] and meta['features']==sha(p)
        assert tuple(map(float,meta['actual_cut']))==(r['cut'],66.,116.)
        assert int(meta['calls'])==r['n']==meta['n'] and meta['gen']==r['gen_seed']
        assert meta['detector']==[r['det_seed']] and meta['n_invalid_qq']==0
        assert not (used&{r['gen_seed'],r['det_seed']})
        used.update([r['gen_seed'],r['det_seed']])
        mask=masks(p)
        assert len(mask)==meta['kept']
        missing=np.setdiff1d(np.arange(r['n']),mask)
        groups.setdefault(k.rsplit('_',1)[0],[]).append(10000*r['gen_seed']+mask)
        full.append(dict(**r,kept=len(mask),failed_indices=' '.join(map(str,missing)),version=meta['version'],
            hepmc_sha256=meta['hepmc_sha256'],features=meta['features'],truth_sha=meta['particles'],
            card_sha=meta['card_hashes'][0],root_sha=meta['root_hashes'][0]))
    assert len(full)==len({r['hepmc_sha256'] for r in full})==324
    assert not set(r['hepmc_sha256'] for r in full)&set(r['hepmc_sha256'] for r in existing)
    save(save_to/'shards.csv',full)
    print('Accepted',sum(r['kept'] for r in full if r['folder']=='prospective'),'of',sum(r['n'] for r in full if r['folder']=='prospective'))
    verify(save_to)
def verify(out):
    shards=rows(out/'shards.csv')
    assert len(shards)==324
    groups={};seeds=set()
    for r,sub in zip(shards,readplans()):
        assert all(str(v)==r[k] for k,v in sub.items())
        a,b=int(r['gen_seed']),int(r['det_seed'])
        assert not seeds&{a,b} and a!=b;seeds.update([a,b])
        uid=10000*a+np.delete(np.arange(int(r['n'])),list(map(int,r['failed_indices'].split())))
        assert len(uid)==int(r['kept'])
        groups.setdefault(r['name'].rsplit('_',1)[0],[]).append(uid)
    power=rows(out/'power_rows.csv')
    allids=[]
    for i in range(20):
        for c in (180,210):
            def get(s):return np.concatenate(groups[f'p{i:02d}_{c}_{s}'])
            for h in ('null','injected'):
                target=get('null')[:12000] if h=='null' else np.r_[get('back')[:10200],get('sig')[:1800]]
                assert len(target)==12000
                gen=np.random.default_rng(76100000+c*1000+i)
                a=np.r_[gen.permutation(np.r_[0:2550,10200:10650]),gen.permutation(np.r_[2550:10200,10650:12000])]
                ids=target[a];z=[r for r in power if int(r['trial'])==i and int(r['cut'])==c and r['hypothesis']==h]
                assert len(z)==6
                for r in z:
                    assert (r['q'],r['q_tr'],r['q_ce'],r['label_sha'])==(digest(ids),digest(ids[:3000]),digest(ids[3000:]),digest(a>=10200,'i1'))
                allids.append(ids)
    u=np.concatenate(allids)
    assert len(u)==len(np.unique(u))==960000
    print('Reconstructed 80 independent target ID lists with 960000 distinct IDs.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--private',type=Path);ap.add_argument('--results',type=Path,default=home/'results')
    cfg=ap.parse_args()
    if cfg.private:main(cfg.private,cfg.results)
    else:verify(cfg.results)
