"""Independent implementation of the finite-template certificate.
g for all templates must be evaluated on aligned calibration rows. Costs are normalized.
No post-certification selection. For k=1 never supply a second nominal readout.
"""
from dataclasses import dataclass
import numpy as np
from luoshen_checks import require

@dataclass(frozen=True)
class Plan:
    s:int
    cap:float
    paired:bool
    alpha:float
    B:float
    a:float
    c:float
    D:float
    offsets:tuple
    maxima:tuple
    counts:tuple

def score(x,y,a,c):
    return .5*(x+y)+a*(x-c)*(y-c)

def support(x,lo,hi):
    require(x.ndim==1 and len(x)>0 and np.all(np.isfinite(x)) and
            x.min()>=lo-1e-12 and x.max()<=hi+1e-12,'vector outside support')

def fit(x,y,q,s,cap,paired,counts,alpha=.04,B=.376):
    require(s in (-1,1) and 0<cap<=1 and 0<alpha<1 and B>0 and
            np.isfinite(B) and len(counts)==3 and all(int(n)==n>0 for n in counts),'invalid configuration')
    m,n,k=counts
    lo,hi=(-cap,1.) if s>0 else (-1.,cap)
    support(x,lo,hi);support(y,lo,hi);support(q,min(0.,s*cap),max(0.,s*cap))
    require(x.shape==y.shape and (paired or np.array_equal(x,y)),'k1 must repeat its single score')
    c=.5*(x+y).mean()
    base=.5*B/np.sqrt(max(((x-c)*(y-c)).mean(),.0001))
    cost=np.log(2/alpha)
    best=None
    for a in [base*l for l in (.4,.6,.8,1.,1.2)]+[.5,1.,1.5,2.,3.,4.]:
        Z=score(x,y,a,c)
        M=hi+a*max(hi-c,c-lo)**2
        G=max(s*cap,0.)
        if paired:
            H=cap*(1+2*a*(hi-c)+a*cap)
        else:
            d=min(cap,hi-c+.5/a)
            H=d*(1+2*a*(hi-c)-a*d)
        offsets=(min(Z.mean(),M-1e-6),min(q.mean(),G-1e-6),0.)
        maxima=(M,G,H)
        variance=Z.var()/m+q.var()/n+.0004/k
        D=min(np.sqrt(2*cost/variance),*(.94*r/(v-u) for r,u,v in zip(counts,offsets,maxima)))
        pred=sum(offsets)+.25*B**2/a+cost/D+.5*variance*D
        if best is None or pred<best[0]:
            best=(pred,Plan(s,cap,paired,alpha,B,a,c,D,offsets,maxima,counts))
    return best[1]

def calibration(cfg,base,second,alternatives):
    """alternatives[j,i]=s*(h_i-g(Y_ji)). Rowwise max includes the nominal."""
    require(alternatives.ndim==2 and alternatives.shape[0]>0 and
            alternatives.shape[1:]==base.shape==second.shape and len(base)==cfg.counts[2],
            'template shapes or row count')
    l,u=(-cfg.cap,1.) if cfg.s>0 else (-1.,cfg.cap)
    support(base,l,u);support(second,l,u);support(alternatives.ravel(),l,u)
    require(np.abs(alternatives-base).max()<=cfg.cap+1e-12 and
            (cfg.paired or np.array_equal(base,second)),'invalid calibration pairing')
    worst=np.maximum(base,alternatives.max(axis=0))
    # Difference of scores, independent of the expanded implementation in joint2k.py.
    adj=worst-base
    return score(second+adj,second+adj,cfg.a,cfg.c)-score(second,second,cfg.a,cfg.c)

def factors(cfg,z,i):
    b=cfg.D/cfg.counts[i]
    require(np.isfinite(z).all() and z.max()<=cfg.maxima[i]+1e-10 and
            b*(cfg.maxima[i]-cfg.offsets[i])<1,'certification support')
    return np.log1p(b*(cfg.offsets[i]-z))

def upper(cfg,x,y,q,b,d,alternatives):
    require(x.shape==y.shape==(cfg.counts[0],) and q.shape==(cfg.counts[1],) and
            (cfg.paired or np.array_equal(x,y)),'row count or k1 error')
    vals=(score(x,y,cfg.a,cfg.c),q,calibration(cfg,b,d,alternatives))
    total=sum(factors(cfg,z,i).sum() for i,z in enumerate(vals))
    return sum(cfg.offsets)+cfg.B**2/(4*cfg.a)+(np.log(2/cfg.alpha)-total)/cfg.D

def design(y,keep):
    require(y.shape==(len(keep),6) and keep.dtype==np.bool_ and np.isfinite(y).all(),'bad design')
    z=y/[60.,260.,1.,45.,50.,1.5]
    dst=np.column_stack([np.ones(len(y)),z,z*z,np.maximum(0.,z[:,0]-.7),np.maximum(0.,z[:,3]-.6)])
    dst[~keep]=0.
    return np.column_stack((dst,~keep))

def fit_bridge(h,A,train):
    u=A[train]
    return np.linalg.solve(u.T@u+.0004*len(u)*np.eye(u.shape[1]),u.T@h[train])

def compare(h,designs,paired,alphas=(.04,.05),cap=.65,B=.376):
    """No file I/O. designs=(nominal, other or None, target, list of CRN matrices)."""
    A,R,Q,alts=designs
    support(h,0.,1.)
    k=2000; t=len(h)//4; r=1500
    require(len(A)==len(h)==(12000 if paired else 24000) and len(Q)==6000 and len(alts)>0 and
            all(len(y)==k for y in alts) and ((R is not None and len(R)==len(A)) if paired else R is None),
            'invalid cache split')
    w=fit_bridge(h,A,slice(k,t))
    g=lambda U:np.clip(U@w,0.,cap)
    u=h-g(A);v=h-g(R) if paired else u
    q=g(Q)
    W=h[:k]-np.stack([g(y) for y in alts])
    ans={}
    for alpha in alphas:
        ends=[]
        for s in (-1,1):
            cfg=fit(s*u[k:t],s*v[k:t],s*q[:r],s,cap,paired,(len(h)-t,len(q)-r,k),alpha,B)
            ends.append(upper(cfg,s*u[t:],s*v[t:],s*q[r:],s*u[:k],s*v[:k],s*W))
        lo=max(0.,-ends[0]);hi=min(1.,ends[1]);empty=lo>hi
        if empty:lo,hi=0.,1.
        ans[alpha]=dict(lo=160*lo,hi=160*hi,width=160*(hi-lo),empty=int(empty))
    return ans
