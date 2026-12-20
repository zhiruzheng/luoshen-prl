"""Independently test signed residual bracketing. Protocol 51a9720. Finite experiment."""
import math,time,sys
import bridge_replay as F
from lab import *
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
sys.path.append(str(repo/'src'))
from signed_residual import signed_bracket
d=F.report
source=root/'compute'/'residual_sample'/'bridge_check'
alpha=.05/(80*7+1)

def evaluation_laws():
    plan=code/'bridge_check.jobs'
    assert sha(plan)=='1b8a2ec26410619f39b44dabe8c3f6b1a29ae49bd6cf740f6437c8aa3987d45a'
    assert plan.read_bytes()==(out/'plans'/plan.name).read_bytes()
    taken=set();mixes=set();logs=[]
    for f in ['independent','r2','confirmation','radius_default','variation']:
        for line in (out/'plans'/(f+'.jobs')).read_text().splitlines():
            taken.update(int(line.split()[k]) for k in [3,4,7])
    data={'P':[],'W':[]}
    total=lost=0
    for j,line in enumerate(plan.read_text().splitlines()):
        f=source/(line.split()[0]+'.npz');n=load(f.with_suffix('.json'))
        assert n['command']==line and n['features']==sha(f)
        assert n['n_invalid_qq']==0 and n['version']=='8.3100000'
        role='P' if j<40 else 'W'
        assert list(map(float,n['actual_cut']))==([180.,66.,116.] if j<40 else [210.,10.,0.])
        uid=[n['gen'],*n['detector']]
        assert not taken.intersection(uid) and len(set(uid))==len(uid)
        assert n['hepmc_sha256'] not in mixes
        taken.update(uid);mixes.add(n['hepmc_sha256'])
        with np.load(f,allow_pickle=False) as z:
            valid=z['has'][:,:2].all(axis=1)
            if j<40:
                total+=int(valid.sum());lost+=int((valid&~z['has2']).sum())
                valid=valid&z['has2']
            assert valid.sum()==n['kept']
            obs={k:z[k][valid].astype('f8') for k in (['X','Y','Y2'] if j<40 else ['X','Y'])}
            assert all(np.isfinite(y).all() for y in obs.values())
            obs['uid']=n['gen']*10000+np.flatnonzero(valid)
            data[role].append(obs)
        logs.append(n)
    assert len(logs)==52 and sum(q['calls'] for q in logs)==258000
    table(d/'validation_shards.csv',logs)
    laws={t:{k:np.concatenate([a[k] for a in v]) for k in v[0]} for t,v in data.items()}
    pi=1 if lost>=total else float(beta.isf(alpha,lost+1,total-lost))
    assert 0<=pi<=1
    bounds=dict(P_n=len(laws['P']['X']),single_n=total,misses=lost,W_n=len(laws['W']['X']),
            P_order=digest(laws['P']['uid']),W_order=digest(laws['W']['uid']),pi=pi,alpha=alpha)
    assert bounds['P_n']+lost==total
    emit(d/'selection.json',bounds)
    print('Separate validation sample',bounds,flush=True)
    return laws['P'],laws['W'],pi

def eb(x,lo,hi):
    assert np.isfinite(x).all() and len(x)>1 and lo<=x.min()<=x.max()<=hi
    L=math.log(2./alpha);n=len(x)
    s=float(x.std(ddof=1));mean=float(x.mean())
    r=math.sqrt(2.*L/n)*s+7.*(hi-lo)*L/(3.*(n-1))
    return dict(n=n,minimum=lo,maximum=hi,mean=mean,sd=s,lo=max(lo,mean-r),hi=min(hi,mean+r))
def interval(v,r,sig,lower,upper,c,pi,B):
    # Seven one-sided events. Only the lower tail of the cross term is used.
    vmax=max(abs(lower-c),abs(upper-c))
    moments={'nominal':eb(r,lower,upper),'signal':eb(sig,lower,upper),'v':eb(v,-1.,1.),
             'cross':eb(v*(r-c),-vmax,vmax)}
    m,w,b,k=[moments[name] for name in ('nominal','signal','v','cross')]
    cov=k['mean']-b['mean']*(m['mean']-c)
    span=lambda term:(term['lo'],term['hi'])
    stat=signed_bracket(nominal=span(m),signal=span(w),witness=span(b),lower_product=k['lo'],center=c,
                   residual_range=(lower,upper),missing_upper=pi,radius=B,fraction=.15)
    assert stat['cov_lower']<=cov+1.e-12
    stat.update(B=B,center=c,nominal=m['mean'],signal=w['mean'],cov=cov)
    return stat,moments

def one(name,j,fixed,P,W,pi):
    a,g=F.weights(name,j)
    assert a['coefficient_sha']==fixed['coefficient_sha'] and a['B']==float(fixed['B'])
    z=F.nominal
    residual=F.response(name,z['X'])-.5*(g(z['Y1'])+g(z['Y2']))
    c=float(residual.mean())
    model=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,max_leaf_nodes=31,l2_regularization=1,
                         min_samples_leaf=40,early_stopping=False,random_state=1156)
    model.fit(z['X'],residual)
    v=np.where(model.predict(P['X'])>c,1.,-1.)
    p=F.response(name,P['X'])-.5*(g(P['Y'])+g(P['Y2']))
    w=F.response(name,W['X'])-g(W['Y'])
    lower=-a['ghi']-1.e-10;upper=1.-a['glo']+1.e-10
    result,terms=interval(v,p,w,lower,upper,c,pi,a['B'])
    shift=.15*(w.mean()-p.mean())
    tag=dict(bridge=name,trial=j)
    result.update(shift_double_background=shift,unit=a['unit'],unit_label='GeV' if a['unit']==160. else 'percentage points',
                  v_key=digest(v,'i1'),p_key=digest(p,'<f8'),w_key=digest(w,'<f8'),coefficient_sha=a['coefficient_sha'])
    return dict(**tag,**result),[dict(**tag,term=k,**v) for k,v in terms.items()]
def summarize(results):
    a=[]
    for name in F.names:
        q=[r for r in results if r['bridge']==name];assert len(q)==20
        u=q[0]['unit']
        z=dict(bridge=name,n=len(q),unit=q[0]['unit_label'],B=q[0]['B'],
               plus=sum(r['positive'] for r in q),minus=sum(r['negative'] for r in q),both=sum(r['both'] for r in q))
        for k in ('shift_double_background','attainable_lower','plus_margin','minus_margin','selection_cost','plus_upper','minus_upper'):
            y=np.array([r[k]*u for r in q])
            z[k]=float(y.mean());z[k+'_min']=float(y.min());z[k+'_max']=float(y.max())
        a.append(z)
        print(name,z['plus'],z['minus'],z['both'],z['plus_margin_min'],z['minus_margin_min'],flush=True)
    return a
def main():
    F.initialize()
    frozen={(u['bridge'],int(u['trial'])):u for u in read(d/'fit.csv')}
    assert len(frozen)==80
    P,W,pi=evaluation_laws();rows=[];mom=[]
    identity=hashlib.sha256(''.join(sha(i) for i in [Path(__file__),Path(F.__file__),repo/'src/signed_residual.py',d/'fit.csv',d/'validation_shards.csv',d/'selection.json']).encode()).hexdigest()
    tmp=d/'jobs';start=time.monotonic()
    for j in range(20):
        for name in F.names:
            f=tmp/f'{name}_{j:02d}.json'
            if f.is_file():
                item=load(f);assert item['basis']==identity
            else:
                row,qs=one(name,j,frozen[name,j],P,W,pi)
                item=dict(basis=identity,row=row,terms=qs);emit(f,item)
            rows.append(item['row']);mom+=item['terms']
        print(j,len(rows),round(time.monotonic()-start,1),flush=True)
    table(d/'drift.csv',rows);table(d/'moments.csv',mom);table(d/'summary.csv',summarize(rows))
if __name__=='__main__':
    with threadpool_limits(1):main()
