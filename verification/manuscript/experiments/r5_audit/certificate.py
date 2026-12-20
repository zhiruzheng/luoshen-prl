"""Pearson upper certificates, separately for signed means. All bounds in [h]/160."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from data import B,require
from bridge import apply,select
LOG=np.log(50.)
C=1+B**2

def fit_cut(z):
    # Only a proposal. The inequality holds at every fixed t and a>0.
    def cost(t):
        return t+np.sqrt(C*np.mean(np.maximum(z-t,0.)**2))
    t=minimize_scalar(cost,bounds=(-3.,max(z)),method='bounded',options={'xatol':2e-7}).x
    t=min(t,np.mean(z)-.001)
    return float(t)

def parts(z,f,g,t):
    return np.maximum(z-f-t,0.)*np.maximum(z-g-t,0.)

@dataclass(frozen=True)
class Fit:
    t:float
    a:float
    max_s:float
    cs:float
    cq:float
    b:float
    amp:float
    constant:float
    m:int
    n:int

def tune(z,sign,f,g,obs,amp,penalty,m,n,t=None):
    # f,g and obs are in [-amp,0], including failed events.
    require(sign in (-1,1) and m>0 and n>0 and amp>=0 and penalty>=0,'bad input')
    if t is None:t=fit_cut(z-(f+g)/2)
    r=parts(z,f,g,t)
    a=.5*np.sqrt(C/max(r.mean(),1e-10))
    S=a*r
    M=a*max(0.,float(sign>0)+amp-t)**2
    cs,cq=S.mean(),obs.mean()
    V=S.var(ddof=1)+m/n*obs.var(ddof=1)
    b=min(np.sqrt(2*LOG/max(1e-12,m*V)),.95/max(M-cs,1e-12),.95*n/(m*max(-cq,1e-12)))
    k=t+C/(4*a)+penalty
    cfg=Fit(t,a,M,cs,cq,b,amp,k,m,n)
    # Training criterion only. Evaluate log cost, including dispersion in the target stream.
    pred=k+cs+cq+(LOG-m*np.log1p(b*(cs-S)).mean()-n*np.log1p((m*b/n)*(cq-obs)).mean())/(m*b)
    return pred,cfg

def block(cfg,z,f,g,obs,b=None,training=False):
    """Return D,H with e(u)=exp(D*u-H). Only fixed bets on disjoint fresh blocks."""
    b=cfg.b if b is None else b
    m,n=len(z),len(obs)
    require((training and cfg.amp==0 or (m,n)==(cfg.m,cfg.n)) and m>0 and n>0 and
            z.shape==f.shape==g.shape and b>0 and np.isfinite(b),'shape or bet')
    for x in (f,g,obs):
        require(np.isfinite(x).all() and x.min()>=-cfg.amp-1e-12 and x.max()<=1e-12,'invalid witness')
    D=m*b
    require(b*(cfg.max_s-cfg.cs)<1 and -D/n*cfg.cq<1,'unsafe bet')
    S=cfg.a*parts(z,f,g,cfg.t)
    require(np.isfinite(S).all() and S.max()<=cfg.max_s+1e-11,'support')
    L=np.log1p(b*(cfg.cs-S)).sum()+np.log1p((D/n)*(cfg.cq-obs)).sum()
    return np.array([D,D*(cfg.constant+cfg.cs+cfg.cq)-L])

def prior_prefix(z,sign,N):
    """Predictable factors on nominal truth only, including the calibration prefix.
    No outcome from the next block enters any tuning for it.
    """
    out=np.zeros(2)
    cuts=[256,768,1500,len(z)]
    for i,j in zip(cuts,cuts[1:]):
        require(256<=i<j<=len(z),'prefix split')
        u=np.zeros(i); q=np.zeros(2)
        _,cfg=tune(z[:i],sign,u,u,q,0.,0.,N-256,4500)
        v=np.zeros(j-i)
        out+=block(cfg,z[i:j],v,v,q,training=True)
    return out

def end(a):
    return (LOG+a[1])/a[0]

def certify(h,Y,A,R,F,Q,V,cal,paired,s):
    N=len(h); k=N//4; r=1500; m=N-k; n=len(Q)-r
    require(N==(12000 if paired else 24000) and n==4500 and
            0<=h.min()<=h.max()<=1 and len(Y)==N==len(R),'budget or support')
    z=s*h; tr=z[:k]; uv=np.zeros(k); zero=np.zeros(m)
    t=fit_cut(tr)
    pred,prior=tune(tr,s,uv,uv,np.zeros(r),0.,0.,m,n,t)
    P=block(prior,z[k:],zero,zero,np.zeros(n))
    prefix=prior_prefix(tr,s,N)
    b=prior.b*np.sqrt(m/(N-256.))
    P_all=prefix+block(prior,z[k:],zero,zero,np.zeros(n),b)
    # Signed empirical likelihood tilt, used only to propose the bridge.
    w=np.maximum(tr-t,0.)
    w/=w.mean()
    if paired:
        X=np.vstack((Y[:k],R[:k])); keep=np.r_[A[:k],F[:k]]; w=np.tile(w,2)
    else:
        X,keep=Y[:k],A[:k]
    rad,ex=cal['eps2'],cal['exception_hi']
    gap,model=select(X,keep,w,Q[:r],V[:r],rad,ex)
    winner=None
    if gap>0.:
        f=apply(model,Y[:k],A[:k]); g=apply(model,R[:k],F[:k]) if paired else f
        u=apply(model,Q[:r],V[:r],True)
        fee=model[2]*rad**2+ex
        for amp in (.005,.01,.02,.035,.055,.08,.115,.16,.22,.30,.42):
            score,cfg=tune(tr,s,amp*f,amp*g,amp*u,amp,amp*fee,m,n)
            if score<pred:
                pred,winner=score,cfg
    if winner is None:
        J=P; J_all=P_all; amp=0.
    else:
        amp=winner.amp
        f=amp*apply(model,Y[k:],A[k:])
        g=amp*apply(model,R[k:],F[k:]) if paired else f
        u=amp*apply(model,Q[r:],V[r:],True)
        J=block(winner,z[k:],f,g,u)
        J_all=prefix+block(winner,z[k:],f,g,u,winner.b*np.sqrt(m/(N-256.)))
    return dict(positive=end(P),readout=end(J),online_prior=end(P_all),online_readout=end(J_all),
                amplitude=amp,training_gap=gap)
