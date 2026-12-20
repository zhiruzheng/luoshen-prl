"""One-sided, multivariate clipped affine witnesses. Selection on training only."""
import numpy as np
from scipy.optimize import minimize
from luoshen_checks import require

def curves(z,L):
    """min over mixing slopes in [0,1], with the exception floor at -1."""
    a=np.clip(-z/(2*max(L,1e-25)),0.,1.)
    u=a*z+a*a*L
    return np.maximum(-1.,u),np.where(u>-1.,a,0.)

def apply(model,y,keep,obs=False):
    v,b,lam,missing=model
    z=y@v+b
    if obs:
        val=curves(z,(v@v)/(4*lam))[0]
    else:
        val=np.clip(z,-1,0)
    return np.where(keep,val,missing)

def select(ys,mask,wt,obs,valid,rad,exception):
    """Maximize tilt separation as a proposal, not a test. No certification inputs."""
    require(len(wt)==len(mask)==len(ys) and len(obs)==len(valid) and 
            abs(wt.mean()-1)<1e-7 and min(wt)>=0 and rad>0 and 0<=exception<=1,'bad train')
    if mask.sum()<8 or valid.sum()<8:return (-np.inf,None)
    x=ys[mask]; y=obs[valid]
    w=wt[mask]/len(ys)
    faildiff=valid.mean()-w.sum()
    fail=-1. if faildiff<0 else 0.
    dy=w@x/max(w.sum(),1e-16)-y.mean(0)
    def objective(par):
        v=par[:-2]; b=par[-2]; lam=np.exp(par[-1])
        z=x@v+b
        l=v@v/(4*lam)
        u,a=curves(y@v+b,l)
        obj=u.sum()/len(obs)+lam*rad**2+exception-w@np.clip(z,-1,0)-fail*faildiff
        dw=w*((z>-1)&(z<0))
        da=a/len(obs)
        aa=da@a
        grad=np.r_[da@y+aa*v/(2*lam)-dw@x,da.sum()-dw.sum(),lam*rad**2-aa*l]
        return obj,grad
    best=-np.inf
    cfg=None
    cov=np.cov(x.T)
    for reg,scale in ((.12,.28),(2.,.18),(.015,.55)):
        unit=np.linalg.solve(cov+reg*np.eye(len(dy)),dy)
        v=scale*unit/max(1e-9,np.linalg.norm(unit))
        init=np.r_[v,-.5-np.median(y@v),np.log(scale/(2*rad))]
        res=minimize(objective,init,method='L-BFGS-B',jac=True,
                     bounds=[(-6.,6.)]*(len(dy)+1)+[(-8.,6.)],
                     options={'maxiter':42,'ftol':1e-10})
        if np.isfinite(res.fun) and -res.fun>best:
            best=-res.fun
            cfg=(res.x[:-2],res.x[-2],np.exp(res.x[-1]),fail)
    return best,cfg
