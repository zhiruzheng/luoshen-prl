"""Independent split for a bounded replacement diagnostic. No y-data or transport terms."""
from lab import *
sys.path.insert(0,str(repo/'src'))
from paired_support import moment_scores,upper_nonnegative_mean,support_at_radius
from inpac_certifier_core import C2FlatAdditiveSpline as Span
from scipy.optimize import minimize_scalar
def design(x,y,z):
    tr=Span.create(y,sd_y=np.maximum(y.std(0,ddof=1),1.e-6))
    bb=Span.create(x,sd_y=np.maximum(x.std(0,ddof=1),1.e-6))
    def A(model,x):return model.design_mats(x,False)[0]
    p,q=A(tr,y),A(tr,z);h=np.clip(x[:,0],0,160)/160
    f=(p.T@q+q.T@p)/(2*len(y))+1.e-4*np.eye(p.shape[1])
    a,V=np.linalg.eigh(f)
    w=(V/np.maximum(a,1.e-4))@(V.T@(.5*(p.T@h+q.T@h)/len(y)))
    X=A(bb,x);g=.5*(np.clip(p@w,0.,1.)+np.clip(q@w,0.,1.))
    v=np.linalg.solve(X.T@X+2.*np.eye(X.shape[1]),X.T@g)
    def evaluate(x,y,z):
        h=np.clip(x[:,0],0.,160.)/160.
        return h-np.clip(A(tr,y)@w,0,1),h-np.clip(A(tr,z)@w,0,1),h-np.clip(A(bb,x)@v,0,1)
    return evaluate
def scores(sample,arm,s,v):
    x,y,p=sample
    if min(x.min(),y.min())< -1 or max(x.max(),y.max())>1:raise ValueError('bounded bridge or h invalid')
    if arm=='raw_Jensen':return (np.maximum(s*(x+y)/2+v,0.)**2),(1+v)**2
    if arm=='pair_zero':z=0.;cap=0.
    elif arm=='pair_slack':
        cap=.08;z=np.clip(-s*p-v,0.,cap)
    else:raise ValueError(arm)
    return moment_scores(x,y,s,v,z),(1.+v+cap)**2
def run():
    d=out/'05';N=get('nom_monash_k2')
    order=np.random.default_rng(20261217).permutation(len(N['X']))
    fit,tune,test=order[:16000],order[16000:24000],order[24000:]
    assert len(test)==23999
    def grab(ix):return [N[k][ix] for k in ['X','Y1','Y2']]
    model=design(*grab(fit))
    gate=model(*grab(tune));cert=model(*grab(test))
    rows=[];summary=[]
    # One per sign, budget and family. The reference noise proxy never enters these bounds.
    delta=.05/(2*2*3)
    for b in (.376,.465):
        for arm in ['raw_Jensen','pair_zero','pair_slack']:
            total=plugin=0.
            for sign in (1,-1):
                def loss(v):
                    q,_=scores(gate,arm,sign,v)
                    return support_at_radius(max(q.mean(),0),b,v)
                opt=minimize_scalar(loss,bounds=(0.,.8),method='bounded',options={'xatol':1.e-7})
                assert opt.success and 0<=opt.x<=.8
                v=float(opt.x)
                cap_training=scores(gate,arm,sign,v)[1]
                moment,cap=scores(cert,arm,sign,v)
                assert cap_training==cap
                u=upper_nonnegative_mean(moment,cap,delta)
                point=160*support_at_radius(max(0.,moment.mean()),b,v)
                bound=160*support_at_radius(u,b,v)
                total+=bound;plugin+=point
                rows.append(dict(radius=b,method=arm,sign=sign,lambda_frozen=v,score_cap=cap,n_cert=len(test),
                    observed_min=moment.min(),observed_max=moment.max(),mean=moment.mean(),ucb=u,
                    budget=delta,plugin_GeV=point,upper_GeV=bound))
            summary.append(dict(radius=b,method=arm,width_plugin_GeV=plugin,width_cap_GeV=total))
    table(d/'paired_upper.csv',rows);table(d/'support_summary.csv',summary)
    emit(d/'protocol.json',dict(fit=len(fit),tune=len(tune),evaluate=len(test),seed=20261217,fit_order=digest(fit),tune_order=digest(tune),test_order=digest(test),
        source=sha(old/'prod_data/nom_monash_k2.npz'),arm_delta=delta,all_alpha=12*delta,clipped=True,transport_included=False,target_noise_included=False,
        scope='upper bound for the fixed-bridge residual contribution over a nonnegative tilt class'))
    for r in summary:print(r)
if __name__=='__main__':run()
