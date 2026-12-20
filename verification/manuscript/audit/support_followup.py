"""Sharper support bound on bounded scores, with prospective independent-block check."""
from paired_envelope import design,support_at_radius,upper_nonnegative_mean,moment_scores,minimize_scalar
from new_data import *
def score(sample,arm,s,l):
    x,y,p=sample
    assert all(np.isfinite(q).all() and np.max(abs(q))<=1. for q in (x,y,p))
    if not 0<=l<=.8:raise ValueError('threshold')
    if arm=='Jensen':u=np.maximum(s*.5*(x+y)+l,0.)**2
    else:
        cap={'zero':0.,'capped':.08,'projected':1.}[arm]
        a=np.clip(-s*p-l,0.,cap)
        u=moment_scores(x,y,s,l,a)
    # h, g and Tg_hat in [0,1]. For each sign, the shifted factor is
    # between s(h-g)+l and max(s(h-g)+l, s(Tg_hat-g)), hence |factor|<=1+l.
    top=(1+l)**2
    assert np.all(u<=top+1e-13)
    return u,top
def run(name):
    p=out/'05'/name
    if name=='prospective':
        z=[load_group(f'r{i}_180_sim')[0] for i in (18,19)]
        x,y,a,u=[np.concatenate([r[k] for r in z]) for k in ['X','Y','Y2','uid']]
        assert len(np.unique(u))==len(x)>68000
    elif name=='development':
        d=get('nom_monash_k2');x,y,a=[d[k] for k in ['X','Y1','Y2']];u=np.arange(len(x))
    else:raise ValueError(name)
    ii=np.random.default_rng(20261217).permutation(len(x))
    tr,va,te=ii[:16000],ii[16000:24000],ii[24000:]
    model=design(x[tr],y[tr],a[tr])
    tune=model(x[va],y[va],a[va])
    delta=.05/16
    frozen=[]
    for b in (.376,.465):
        for arm in ['Jensen','zero','capped','projected']:
            for s in (1,-1):
                def objective(l):
                    q,_=score(tune,arm,s,l)
                    return support_at_radius(max(0.,q.mean()),b,l)
                v=minimize_scalar(objective,bounds=(0.,.8),method='bounded',options={'xatol':1.e-7})
                assert v.success
                frozen.append(dict(B=b,arm=arm,sign=s,threshold=v.x))
    emit(p/'choices.json',dict(choices=frozen,seed=20261217,n=len(x),eval=len(te),fit=digest(u[tr]),tune=digest(u[va]),evaluate=digest(u[te]),
                              alpha=delta*16,delta=delta,source=digest(x,'<f8'),data_noise=False,transport=False))
    test=model(x[te],y[te],a[te]);calc=[]
    for r in frozen:
        v=r['threshold']
        q,cap=score(test,r['arm'],r['sign'],v)
        z=upper_nonnegative_mean(q,cap,delta)
        calc.append(dict(**r,n=len(te),sample=q.mean(),ucb=z,cap=cap,max_score=q.max(),min_score=q.min(),
                         upper_GeV=160*support_at_radius(z,r['B'],v),plugin_GeV=160*support_at_radius(max(q.mean(),0.),r['B'],v)))
    table(p/'scores.csv',calc)
    both=[]
    for i in range(0,len(calc),2):
        l,r=calc[i:i+2]
        assert l['B']==r['B'] and l['arm']==r['arm'] and l['sign']==-r['sign']
        both.append(dict(B=l['B'],arm=l['arm'],upper_GeV=l['upper_GeV']+r['upper_GeV'],plugin_GeV=l['plugin_GeV']+r['plugin_GeV']))
    table(p/'two_sided.csv',both)
    print(name,len(te),[(v['arm'],round(v['upper_GeV'],6)) for v in both])
if __name__=='__main__':run(sys.argv[1])
