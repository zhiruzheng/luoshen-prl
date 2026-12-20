"""Match the Gaussian reference to the scored mass and certify a two-point floor.

Use --check for a standalone recomputation from the included receipts. No
generator, detector, model fitting or quadrature package is needed for that.
"""
import math, json, csv, sys
from pathlib import Path
from statistics import NormalDist

def phi(x):
    return math.exp(-.5*x*x)/math.sqrt(2*math.pi)
def Phi(x):
    return .5*math.erfc(-x/math.sqrt(2))
def clipped(mu,sd):
    a,b=-mu/sd,(160.-mu)/sd
    return mu*(Phi(b)-Phi(a))+sd*(phi(a)-phi(b))+160.*Phi(-b)
def norm(a):
    return phi(a)+a*Phi(a)
def radius(a):
    return math.sqrt(((1.+a*a)*Phi(a)+a*phi(a))/norm(a)**2-1.)
def simpson(fn,left,right,n=8192):
    if n%2 or not left<right:raise ValueError("Simpson grid")
    d=(right-left)/n
    return (fn(left)+fn(right)+math.fsum(fn(left+d*i)*(4 if i%2 else 2) for i in range(1,n)))*d/3
def compute(rec):
    mu=rec['mu'];s=rec['sigma_m'];v=rec['sigma_zeta'];det=rec['sigma_det']
    delta=s*v/math.hypot(s,v)
    noise=math.sqrt(s*s-delta*delta)
    p=Phi(-mu/s)+Phi((mu-160)/s)
    values=[]
    for B,a in ((.376,2.649),(.465,2.112)):
        shift=delta*math.sqrt(math.log1p(B**2))
        kshift=delta*B
        r=radius(a)
        assert r<B and B-r<.0002
        c=norm(a)
        lower=1.8*delta*(Phi(a)-p)/c
        # Independent verification by integrating over the hidden coordinate.
        # The reported inequality is analytic and does not use this quadrature.
        w=lambda z:max(0.,a+z)/c
        h=lambda z:clipped(mu+delta*z,noise)
        one=simpson(lambda z:w(z)*phi(z),-a,12.)
        second=simpson(lambda z:w(z)**2*phi(z),-a,12.)
        raw=simpson(lambda z:2*delta*z*w(z)*phi(z),-a,12.)
        diff=simpson(lambda z:(h(z)-h(-z))*w(z)*phi(z),-a,12.)
        twice=2*simpson(lambda z:(h(z)-h(-z))*.5*2*z*phi(z)/c,0.,a)
        twice+=simpson(lambda z:(h(z)-h(-z))*(z+a)*phi(z)/c,a,12.)
        assert abs(one-1)<1e-10 and abs(second-r*r-1)<1e-10
        assert abs(raw-2*delta*Phi(a)/c)<2e-10 and lower<=.9*diff<=.9*raw
        assert abs(twice-diff)<2e-10 and abs(Phi(a)-NormalDist().cdf(a))<1e-14
        assert abs(1.8*shift-rec['original_chi2'][str(B)])<1e-12
        assert abs(1.8*kshift-rec['original_KL'][str(B)])<1e-12
        values.append(dict(B=B,mean=mu,sd=s,sd_Y=math.sqrt(s*s+v*v+det*det),
            sd_hidden=delta,nominal_outside=p,shift=shift,shift_raw_gap=2*shift,
            shift_raw_bound=1.8*shift,shift_clipped_bound=.9*(clipped(mu+shift,s)-clipped(mu-shift,s)),
            kl_raw_bound=1.8*kshift,kl_clipped_bound=.9*(clipped(mu+kshift,s)-clipped(mu-kshift,s)),
            a=a,normalizer=c,tilt_radius=r,tilt_raw_gap=raw,tilt_clipped_gap=diff,
            analytic_clipped_bound=lower,numerical_clipped_bound=.9*diff,
            normalization_check=one,radius_sq_check=second-1,quadrature_agreement=abs(twice-diff)))
    return values
def receipt():
    from lab import get,data,old,release,sha,digest,np
    family='strict_lb_and_external_baselines'
    source=data(family)['pillar1_strict_lower_bounds']['exact_continuous_calibrated_CMS_LB']
    q=source['B0376']
    t=data('q4_info_limit_audit')['observables']['mean_mass']['rung3_6D_universal_kernel']
    x=get('nom_monash_k2')['X'][:,0];h=np.clip(x,0,160)
    assert len(h)==47999 and abs(h.std(ddof=1)-q['sig_m_GeV'])<1.e-12
    assert q['sig_zeta_GeV']==t['sd_microHepMC'] and q['sig_det_GeV']==t['sd_jitter']
    assert all(source['B0465'][k]==q[k] for k in ['sig_m_GeV','sig_zeta_GeV','sig_det_GeV'])
    orig=lambda law:{str(m['B']):m[law]['strict_LB_TV0_all_nQ_GeV'] for k,m in source.items() if k in ('B0376','B0465')}
    files=[old/'prod_data/nom_monash_k2.npz']+[release/'results'/('real_cpp_'+f+'.json') for f in [family,'q4_info_limit_audit']]
    return dict(mu=float(h.mean()),raw_mean=float(x.mean()),n=len(x),changed=int((x!=h).sum()),raw_sd=float(x.std(ddof=1)),
        sigma_m=q['sig_m_GeV'],sigma_zeta=q['sig_zeta_GeV'],sigma_det=q['sig_det_GeV'],
        original_chi2=orig('exact_chi2_ball_LB'),original_KL=orig('exact_KL_halfB2_ball_LB'),
        source_files={p.name:sha(p) for p in files},clipped_f64=digest(h,'<f8'))
def run(check):
    if check:
        dest=Path(__file__).resolve().parents[2]/'evidence/08'
        rec=json.loads((dest/'calibration.json').read_bytes())
        tab=compute(rec)
        with (dest/'gaussian_bounds.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(tab)==2
        for old,new in zip(rows,tab):
            assert set(old)==set(new)
            for k in old:assert abs(float(old[k])-new[k])<1e-9,k
    else:
        from lab import out,emit,table
        rec=receipt();dest=out/'08'
        emit(dest/'calibration.json',rec)
        tab=compute(rec);table(dest/'gaussian_bounds.csv',tab)
    for t in tab:
        print('B %.3f. Raw shift %.7f, clipped shift %.7f, clipped tilt analytic %.7f, numerical %.7f, radius %.7f' %
            tuple(t[k] for k in ('B','shift_raw_bound','shift_clipped_bound','analytic_clipped_bound','numerical_clipped_bound','tilt_radius')))
if __name__=='__main__':run('--check' in sys.argv)
