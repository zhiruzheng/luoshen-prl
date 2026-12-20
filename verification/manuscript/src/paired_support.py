"""Upper support of a fixed residual under a nonnegative chi-square tilt.

All tuning is external to the test sample. This module does not estimate
the detector-data mean or the transport mismatch.
"""
import math
import numpy as np

def moment_scores(left,right,sign,threshold,slack):
    """E[(sR+v+d)(sR'+v+d)|X] >= (s E[R|X]+v)_+^2 if d(X)>=0."""
    x=np.asarray(left,dtype=float);y=np.asarray(right,dtype=float)
    d=np.broadcast_to(np.asarray(slack,dtype=float),x.shape)
    if x.ndim!=1 or x.shape!=y.shape or len(x)==0 or not np.isfinite([x,y,d]).all():
        raise ValueError("finite aligned vectors required")
    if sign not in (-1,1) or not math.isfinite(threshold) or np.min(d)<0:
        raise ValueError("invalid sign, threshold or slack")
    z=threshold+d
    return (sign*x+z)*(sign*y+z)

def upper_nonnegative_mean(scores,upper,delta,fraction=0.95):
    """Fixed-fraction inversion for iid scores <= upper with nonnegative mean.

    A lower bound on the individual scores is unnecessary. The scale, bet,
    and all data-dependent transforms must be determined before this sample.
    The returned bisection endpoint is rounded toward the upper bracket.
    """
    q=np.asarray(scores,dtype=float)
    if not (q.ndim==1 and len(q)>0 and np.isfinite(q).all() and math.isfinite(upper)
            and upper>0 and 0<delta<1 and 0<fraction<1 and np.all(q<=upper)):
        raise ValueError("invalid observations, cap, error budget or bet")
    a,b=0.,float(upper)
    target=-math.log(delta)
    for _ in range(64):
        mid=a+(b-a)*.5
        if mid==a or mid==b:break
        # The algebraically equivalent 1 + fraction * (mid - q)/(upper-mid)
        # is less stable near the cap.
        value=float(np.log((1.-fraction)+fraction*((upper-q)/(upper-mid))).sum())
        if value>=target:b=mid
        else:a=mid
    return min(upper,float(np.nextafter(b,math.inf))+1.e-12*max(1.,upper))

def support_at_radius(upper_second,radius,threshold):
    if not np.isfinite([upper_second,radius,threshold]).all() or min(upper_second,radius)<0:
        raise ValueError("invalid second moment or radius")
    return math.sqrt((1.+radius*radius)*upper_second)-threshold
