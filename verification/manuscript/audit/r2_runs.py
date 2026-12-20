"""Supplemental R2 blocks with independent A14 observations as fixed in 83fe533."""
from fresh_runs import *
r2plan=code/'r2.jobs'
assert sha(r2plan)=='79a5b274c3f96663d18b0af0736541ec64a5e654f644fd74c2713490946e90f3'
assert r2plan.read_bytes()==(out/'plans'/'r2.jobs').read_bytes()
folder=out/'01'/'R2'
def evaluate(i):
    label=f'a{i:02d}_180_alt_'
    lines=[r for r in r2plan.read_text().splitlines() if r.startswith(label)]
    assert len(lines)==4
    paths=fresh/'supplemental'
    notes=[];data=[]
    for l in lines:
        key=l.split()[0]
        m=load(paths/(key+'.json'));file_=paths/(key+'.npz')
        assert l==m['command'] and m['features']==sha(file_) and list(map(float,m['actual_cut']))==[180.,66.,116.]
        assert float(m['version'])==8.31 and m['calls']==4100
        with np.load(file_,allow_pickle=False) as fx:
            z=dict(fx)
        keep=z['has'][:,:2].all(1)
        assert keep.sum()==m['kept'] and len(keep)==4100
        notes.append(m);data.append(dict(X=z['X'][keep].astype(float),Y=z['Y'][keep].astype(float),
                uid=m['gen']*10000+np.flatnonzero(keep)))
    a={k:np.concatenate([r[k] for r in data])[:16000] for k in ('X','Y','uid')}
    assert len(np.unique(a['uid']))==16000
    nom,_=load_group(f'r{i:02d}_180_sim')
    scale=np.maximum(nom['Y1' if 'Y1' in nom else 'Y'][:2000].std(0,ddof=1),1e-6)
    nom['Y1']=nom['Y']
    n=R.select(nom,slice(2000,None))
    R.setup(n,scale)
    row=mass(i,180,n,a,{},'R2',cases[1],.376)
    return dict(mass=row,production=notes,hash=sha(__file__)+fingerprint())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stop',type=int,default=20)
    args=p.parse_args()
    for i in range(args.stop):
        path=folder/f'block_{i:02}.json'
        if path.exists():
            assert load(path)['hash']==sha(__file__)+fingerprint()
            continue
        z=evaluate(i);emit(path,z)
        print('R2',i,round(z['mass']['diff'],5),flush=True)
