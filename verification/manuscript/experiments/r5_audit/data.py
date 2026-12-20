import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import numpy as np
from luoshen_checks import load_cache,calibrate_crn,audit_pools,require,cache_digest
B=.376
def inputs(root):
    files=[Path(root)/f for f in ('g4_py8_nom_32k.npz','g4_hw7_pair_10k.npz')]
    p=load_cache(files[0],True);q=load_cache(files[1],True)
    audit=audit_pools(dict(nom=p,hw=q))
    audit['hash']={f.name:cache_digest(f) for f in files}
    return p,q,audit
def get(p,q,det,mu,t):
    k=det[0]+str(mu)+'_'
    rng=np.random.default_rng(330000+1000*mu+(0 if det=='pf' else 500)+137*t)
    i=2000+rng.permutation(len(p['X'])-2000)[:24000]
    iq=rng.choice(len(q['X']),size=6000,replace=False)
    require(len(np.unique(i))==24000 and len(np.unique(iq))==6000,'invalid indices')
    def view(pool,key,idx):
        return pool[k+key][idx].astype(float),pool[k+key+'_has'][idx]
    y,m=view(p,'1',i)
    yj,mj=view(p,'j',i[:2000])
    y2,m2=view(p,'ind' if mu else '2',i[:12000])
    z,h=view(q,'j',iq)
    ref=y[2000:3000][m[2000:3000]]
    sd=np.maximum(ref.std(0),1e-3);u=ref.mean(0)
    cal=calibrate_crn(y[:2000],m[:2000],yj,mj,sd,B,1.)
    def standard(y,m):
        return np.where(m[:,None],(y-u)/sd,0.)
    return (p['X'][i].astype(float),standard(y,m),m,standard(y2,m2),m2,standard(z,h),h,cal,i,iq)
