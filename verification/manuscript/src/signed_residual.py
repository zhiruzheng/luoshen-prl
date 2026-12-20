"""Sufficient bounds for the two residual signs of a fixed bridge. No fitting or file I/O."""
from math import isfinite

def signed_bracket(*, nominal, signal, witness, lower_product, center, residual_range,
                   missing_upper, radius, fraction):
    """All intervals concern selected populations, and product means v(R-center).

    The witness v takes values in [-1,1]. Unconditional validity requires the
    bounds on the input moments to hold jointly. Return separate lower margins
    for E_target[R] and -E_target[R]. The global Pearson divergence is not tested.
    """
    pairs=(nominal,signal,witness,residual_range)
    if any(len(x)!=2 or x[0]>x[1] for x in pairs):
        raise ValueError('ordered intervals required')
    if not all(isfinite(float(q)) for x in pairs for q in x) or not all(map(isfinite,(lower_product,center))):
        raise ValueError('finite moments required')
    lo,hi=residual_range
    if not (0<=fraction<=1 and 0<=missing_upper<=1 and 0<=radius<=.5):
        raise ValueError('wrong probability or radius outside [0, 0.5]')
    if not (-1<=witness[0]<=witness[1]<=1 and lo<=center<=hi):
        raise ValueError('invalid witness or center')
    if not all(lo<=v<=hi for t in (nominal,signal) for v in t):
        raise ValueError('invalid residual mean range')
    cov_low=lower_product-max(v*(m-center) for m in nominal for v in witness)
    omission=(1-fraction)*missing_upper*(hi-lo)
    plus=fraction*(signal[1]-nominal[0])+omission
    minus=fraction*(nominal[1]-signal[0])+omission
    bound=radius*cov_low
    return dict(cov_lower=cov_low,selection_cost=omission,plus_upper=plus,minus_upper=minus,
          attainable_lower=bound,plus_margin=bound-plus,minus_margin=bound-minus,
          positive=int(bound>=plus),negative=int(bound>=minus),both=int(bound>=max(plus,minus)))
