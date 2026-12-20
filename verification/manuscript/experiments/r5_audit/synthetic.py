"""Independent finite-support experiments. No Geant4 or Delphes labels."""
import itertools,sys,json
from pathlib import Path
import numpy as np
from templates import fit,score,factors,calibration
from scipy.stats import beta
from luoshen_checks import require
from threadpoolctl import threadpool_limits

def simulations(nrep=10000):
    seed=5121907
    rng=np.random.default_rng(seed)
    X,E,F=np.array(list(itertools.product([0.,1.],[-1.,1.],[-1.,1.]))).T
    h=.18+.25*X
    base=h+.018*E
    rep=h+.018*F
    p=np.full(len(X),1./len(X))
    g={z:base*(1+z/100) for z in (-2.5,0.,1.25,2.5)}
    # A deliberate threshold excursion. The extreme scales still give the original values.
    bump=g[1.25]+.11
    require(bump.max()<.65,'bump support')
    maps={'two':np.array([g[2.5]]),'three':np.array([g[-2.5],g[2.5]]),
          'four':np.array([g[-2.5],g[2.5],bump])}
    scenarios=[('two','plus',g[2.5],True),('two','down',g[-2.5],False),
               ('two','mid_linear',g[1.25],True),('three','down',g[-2.5],True),
               ('three','mid_linear',g[1.25],True),
               ('three','event_choice',np.where(E>0,g[-2.5],g[2.5]),True),
               ('three','mid_jump',bump,False),('four','mid_jump',bump,True)]
    out=[]
    for tilt in (-1,1):
        w=1+tilt*.376*(2*X-1);q=p*w; truth=q@h
        require(abs(p@(w-1)**2-.376**2)<1e-12 and abs(q.sum()-1)<1e-12,'bad prior')
        for pair in (False,True):
            m,n,k=(9000 if pair else 18000),4500,2000
            T=rng.choice(len(h),1000 if pair else 4000,p=p)
            V=rng.choice(len(h),1500,p=q)
            S=rng.multinomial(m,p,nrep);Q=rng.multinomial(n,q,nrep);J=rng.multinomial(k,p,nrep)
            for tag,mode,obs,inside in scenarios:
                result=[]
                for s in (-1,1):
                    x=s*(h-base);y=s*(h-rep) if pair else x;z=s*obs
                    cfg=fit(x[T],y[T],z[V],s,.65,pair,(m,n,k),alpha=.05)
                    a=score(x,y,cfg.a,cfg.c)
                    other=s*(h[None,:]-maps[tag])
                    fee=calibration(cfg,np.tile(x,k//8),np.tile(y,k//8),np.tile(other,(1,k//8)))[:8]
                    K=sum(cfg.offsets)+.25*cfg.B**2/cfg.a
                    terms=[factors(cfg,u,i) for i,u in enumerate((a,z,fee))]
                    t=(S@terms[0]+Q@terms[1]+J@terms[2])
                    result.append(K+(np.log(40)-t)/cfg.D)
                    # Exact expected e at the true signed mean, using iid row products.
                    logE=cfg.D*(s*truth-K)+sum(r*np.log(prob@np.exp(u)) for r,prob,u in
                                                       zip((m,n,k),(p,q,p),terms))
                    if inside:require(logE<=1e-8,'expectation check')
                lo,hi=-result[0],result[1];empty=lo>hi
                cover=int(np.sum(((lo<=truth)&(truth<=hi))|empty))
                out.append(dict(tilt=tilt,k=1+int(pair),family=tag,scenario=mode,in_scope=inside,
                           n=nrep,covered=cover,empty=int(empty.sum()),truth=truth,
                           cp95_lower=float(beta.ppf(.05,cover,nrep-cover+1)) if cover else 0.))
    return dict(seed=seed,scope='Synthetic discrete law only. Fixed training in each design. Rows reused across comparisons.',rows=out)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        result=simulations()
    with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    for row in result['rows'][:8]:
        print(row['family'],row['scenario'],[r['covered'] for r in result['rows'] if r['family']==row['family'] and r['scenario']==row['scenario']])
