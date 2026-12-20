"""Shared loaders for the follow-up. Cache and output roots must be disjoint."""
from pathlib import Path
import json,os,sys,hashlib,csv,contextlib
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'
import numpy as np
code=Path(__file__).resolve().parent
repo=code.parent
root=Path(os.environ.get("LS_FIVE",repo.parent)).resolve()
base=Path(os.environ.get("LS_BASE",root/"inputs")).resolve()
prior=Path(os.environ.get("LS_PRIOR",root/"prior")).resolve()
old=base/'server'
release=base/'original'
out=root/'evidence'
assert out.resolve() not in [base,prior,old,release]
for d in [out,root/'logs',root/'tmp',root/'compute',root/'provenance']:d.mkdir(exist_ok=True,parents=True)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as fp:
        for b in iter(lambda:fp.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def digest(a,dt='<i8'):
    return hashlib.sha256(np.ascontiguousarray(a,dtype=dt).tobytes()).hexdigest()
def emit(f,data):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_name(f.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda z:z.tolist() if isinstance(z,(np.generic,np.ndarray)) else str(z))+'\n',encoding='utf-8')
    tmp.replace(f)
def read(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as fd:return list(csv.DictReader(fd))
def table(f,records):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    a=list(records)
    if not a:raise ValueError('refusing empty CSV '+str(f))
    tmp=f.with_name(f.name+f'.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(dict.fromkeys(k for r in a for k in r)))
        w.writeheader();w.writerows(a)
    tmp.replace(f)
def load(f):return json.loads(Path(f).read_bytes())
def data(k):return load(release/'results'/('real_cpp_'+k+'.json'))
cases=('R1_Real_Closure','R2_Real_A14','R3_Real_Herwig7','R4_Real_BoostedW_BSM','R5_Real_Herwig7_JES25','R5_strict_P0_to_P_CRN')
def get(n):
    with np.load(old/'prod_data'/(n+'.npz'),allow_pickle=False) as z:return {k:z[k].astype('f8') for k in z.files if k in ('X','Y','Y1','Y2','Y1_jes')}
def pool(n):
    with np.load(base/'pool'/(n+'.npz'),allow_pickle=False) as z:return {k:z[k].astype('f8') if k in ('X','Y','Y2','jes') else z[k] for k in z.files}
def inputs():
    a=get('nom_monash_k2')
    b=[]
    for j,n in enumerate(['obs_closure_monash','obs_a14','obs_herwig7','obs_zw_signal','obs_herwig7_jes25']):
        d=get(n);d['uid']=100000*j+np.arange(len(d['X']));b.append(d)
    return a,b
def mix(a,b,permuted=True):
    rng=np.random.default_rng(20261216)
    assert len(a['X'])>=13600 and len(b['X'])>=2400
    ix=rng.permutation(len(a['X']))[:13600] if permuted else np.arange(13600)
    iw=rng.permutation(len(b['X']))[:2400] if permuted else np.arange(2400)
    j=rng.permutation(16000) if permuted else np.arange(16000)
    return {k:np.concatenate([a[k][ix],b[k][iw]])[j] for k in ['X','Y','uid']}
def select_version(v):
    paths={'historical':[old],'release':[release/'src',release/'experiments'],'corrected':[repo/'src',repo/'experiments']}
    if 'inpac_certifier_core' in sys.modules:raise RuntimeError("select version before importing study code")
    sys.path[:0]=[str(k) for k in paths[v]]
def pick(c,i,nom,obs):
    seed=10000+137*i+sum(map(ord,c))%997
    rng=np.random.default_rng(seed)
    return seed,rng.permutation(len(nom['X']))[:32000],rng.permutation(len(obs['X']))[:12000]
def folds(nom_ids,q_ids):
    return {**{k:digest(nom_ids[x:y]) for k,x,y in [('k1_tr',0,8000),('k1_ce',8000,32000),('k2_tr',0,4000),('k2_ce',4000,16000)]},'q_tr':digest(q_ids[:3000]),'q_ce':digest(q_ids[3000:])}
def observe(fn,args,names):
    """Capture named final locals without changing estimator source or return type."""
    final={}
    def hook(frame,event,retval):
        if event=="return" and frame.f_code is fn.__code__:
            state=frame.f_locals
            final.update((k,state[k]) for k in names if k in state)
    prev=sys.getprofile()
    sys.setprofile(hook)
    try:r=fn(*args)
    finally:sys.setprofile(prev)
    if set(final)!=set(names):raise ValueError("missing locals "+str(set(names)-set(final)))
    return r,final
