"""Alternative quadratic proposal with a global upper envelope. Uses no shift direction."""
import numpy as np
from scipy.optimize import minimize
from bridge import select as linear
from luoshen_checks import require
ALPHA=(1.,.75,.5,.25)
def raw(x,v,b,M):
    return (x@M*x).sum(axis=1)+x@v+b

def dual(x,v,b,lam,M,derivative=False):
    # min over alpha. Every term by itself globally majorizes the good-pair objective.
    d=len(v)
    require(lam>max(0.,np.linalg.eigvalsh(M)[-1]),'unbounded quadratic dual')
    l=x@M
    val=(x*l).sum(axis=1)+x@v+b
    grad=l+.5*v
    bound=np.zeros(len(x))
    if derivative:
        slopes=np.zeros(len(x))
        shifts=np.zeros_like(x)
    for a in ALPHA:
        shift=grad@np.linalg.inv((lam/a)*np.eye(d)-M)
        score=a*(val+(shift*grad).sum(axis=1))
        ok=score<bound
        bound=np.minimum(bound,score)
        if derivative:
            slopes[ok]=a
            shifts[ok]=shift[ok]
    if not derivative:return np.maximum(-1.,bound)
    slopes[bound<=-1.]=0.
    return np.maximum(-1.,bound),slopes,shifts

def apply(model,y,keep,obs=False):
    v,b,lam,missing,M=model
    if obs:
        val=dual(y,v,b,lam,M)
    else:
        val=np.clip(raw(y,v,b,M),-1.,0.)
    return np.where(keep,val,missing)

def select(ys,mask,wt,obs,valid,rad,exception):
    _,model=linear(ys,mask,wt,obs,valid,rad,exception)
    if model is None:return -np.inf,None
    v0,b0,lam0,fail=model
    x=ys[mask]; y=obs[valid]; w=wt[mask]/len(ys)
    faildiff=valid.mean()-w.sum()
    d=len(v0)
    def unpack(par):
        v=par[:d]; b=par[d]; scale=np.exp(par[d+1])
        A=par[d+2:].reshape(d,d); M=(A+A.T)/2
        e,U=np.linalg.eigh(M)
        lam=scale+max(0.,e[-1])
        dM=np.outer(U[:,-1],U[:,-1]) if e[-1]>0 else np.zeros_like(M)
        return v,b,lam,M,dM,scale
    def objective(par):
        v,b,lam,M,dM,scale=unpack(par)
        z=raw(x,v,b,M)
        u,a,shift=dual(y,v,b,lam,M,True)
        obj=u.sum()/len(obs)+lam*rad**2+exception-w@np.clip(z,-1,0)-fail*faildiff
        dw=w*((z>-1)&(z<0))
        chosen=y+shift
        dl=rad**2-(shift[a>0]**2).sum()/len(obs)
        da=a/len(obs)
        dg=(chosen.T*da)@chosen-(x.T*dw)@x+dl*dM
        grad=np.r_[da@chosen-dw@x,da.sum()-dw.sum(),dl*scale,dg.ravel()]
        return obj,grad
    init=np.r_[v0,b0,np.log(lam0),np.zeros(d*d)]
    res=minimize(objective,init,method='L-BFGS-B',jac=True,
                 bounds=[(-6.,6.)]*(d+1)+[(-8.,6.)]+[(-2.,2.)]*(d*d),
                 options={'maxiter':27,'ftol':1e-9})
    v,b,lam,M,_,_=unpack(res.x)
    return -res.fun,(v,b,lam,fail,M)
