"""Leave-one-block-out signed drift check on the published attempted-call bridges."""
import os,sys,math,json,time,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import second_attempts as a
from signed_residual import signed_bracket
home=Path(__file__).resolve().parent
pub=Path(os.environ['LS_SHIP'])
ev=pub/'verification/evidence'
out=home/'p0'
alpha=.05/(200*7)
rows={(int(r['cut']),int(r['trial']),r['scenario']):r for r in a.read(ev/'08/attempt_trials.csv')}
a.driver.C2FlatAdditiveSpline=a.MissingSpline
a.fresh=Path(os.environ['LS_FRESH'])
assert a.sha(a.source/'shards.csv')==a.sha(ev/'03/blocks/shards.csv')
assert len(rows)==100 and __debug__
def capture(i,cut,scenario,n,t):
    real=a.observe
    fields={}
    def obs(fn,args,keys):
        q,tmp=real(fn,args,[*keys,'fam'])
        fields.update(tmp)
        return q,tmp
    a.observe=obs
    try:record=a.analyze(i,cut,scenario,n,t)
    finally:a.observe=real
    prev=rows[cut,i,scenario]
    assert set(record)==set(prev)
    for k,x in record.items():
        if str(x)!=prev[k]:assert math.isclose(float(x),float(prev[k]),abs_tol=1e-10,rel_tol=1e-12),(k,x,prev[k])
    return fields,record
def limit(x,L,H):
    assert L<=x.min()<=x.max()<=H and np.isfinite(x).all()
    n=len(x);v=x.std(ddof=1);m=x.mean();z=math.log(2/alpha)
    rad=math.sqrt(2*z/n)*v+7*(H-L)*z/(3*(n-1))
    return dict(mean=float(m),sd=float(v),n=n,L=L,H=H,lo=max(L,float(m-rad)),hi=min(H,float(m+rad)))
def margins(moms,c,b,f):
    def lohi(k):return moms[k]['lo'],moms[k]['hi']
    m=moms['p']
    return signed_bracket(nominal=lohi('p'),signal=lohi('target'),witness=lohi('v'),
        lower_product=moms['cross']['lo'],center=c,residual_range=(m['L'],m['H']),missing_upper=0.,radius=b,fraction=f)
def h(z):return np.clip(z['X'][:,0],0.,160.)/160
def load_pool(cut):
    cache=home/'private'/'mapped'
    cache.mkdir(parents=True,exist_ok=True)
    pool=[{} for i in range(20)]
    allz={}
    for role in (['sim','bg','alt','zw'] if cut==180 else ['sim','bg','zw']):
        for i in range(20):
            z=a.data_set(i,cut,role)[0]
            n=len(z['X'])
            if i==0:
                allz[role]={k:np.memmap(cache/f'{cut}_{role}_{k}.bin',dtype=v.dtype,mode='w+',shape=(20*n,*v.shape[1:])) for k,v in z.items()}
            for k,v in z.items():allz[role][k][n*i:n*(i+1)]=v
            pool[i][role]={k:v[n*i:n*(i+1)] for k,v in allz[role].items()}
        for v in allz[role].values():v.flush()
    return pool,allz
def stack(pool,role):
    return blocks[role]
def drop(z,i,n):
    assert len(z)==n*20
    return np.concatenate((z[:n*i],z[(i+1)*n:]))
def spline(f,ws,Y):
    y=np.zeros((len(Y),len(ws)))
    for j,ks in enumerate(f.knots_list):
        u=np.clip(Y[:,j]/f.sd_y[j],f.lo_list[j],f.hi_list[j])
        k=f.offsets[j]
        c=f.P_list[j]@np.column_stack([w[k:k+f.n_red[j]] for w in ws])
        y+=BSpline(ks,c,3)(u)
    y[Y[:,-1]==0]=0
    return y
def check(cut,i,tag,pool,sims,alt):
    n,b=pool[i]['sim'],pool[i]['bg']
    t=b if tag=='R1' else pool[i]['alt'] if tag=='R2' else a.mixture(b,pool[i]['zw'],i,cut)
    F,rec=capture(i,cut,tag,n,t)
    f=F['fam']; ws=[F['br1']['w'],F['br2']['w']]
    ix=F['idx32']
    for key in ['Y','Y2']:
        pred=spline(f,ws,n[key][ix[:4000]])
        exact=f.design_mats(n[key][ix[:4000]],False)[0]@np.array(ws).T
        assert np.max(np.abs(pred-exact))<1e-11
    # Predictions are rowwise. Remove the fitted block before evaluating every validation moment.
    rp=h(sims)[:,None]-.5*(spline(f,ws,sims['Y'])+spline(f,ws,sims['Y2']))
    rt=h(alt)[:,None]-spline(f,ws,alt['Y'])
    result=[]
    for j,k in enumerate((1,2)):
        train=ix[:8000 if k==1 else 4000]
        fit=n['X'][train]
        res=h(n)[train]-spline(f,ws,n['Y'][train])[:,j] if k==1 else rp[36000*i+train,1]
        c=float(res.mean())
        tree=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,max_leaf_nodes=31,
            l2_regularization=1,min_samples_leaf=40,early_stopping=False,random_state=1156)
        tree.fit(fit,res)
        v=np.where(drop(tree.predict(sims['X']),i,36000)>c,1.,-1.)
        p=drop(rp[:,j],i,36000);target=drop(rt[:,j],i,len(alt['X'])//20)
        lo,hi=F['br'+str(k)]['g_range']
        L,H=-float(hi)-1.e-10,1.-float(lo)+1.e-10
        maxd=max(abs(L-c),abs(H-c))
        moments={'p':limit(p,L,H),'target':limit(target,L,H),'v':limit(v,-1.,1.),
                 'cross':limit(v*(p-c),-maxd,maxd)}
        b=rec['B'];frac=.15 if tag=='R4' else 1.
        stats=margins(moments,c,b,frac)
        row=dict(cut=cut,trial=i,setting=tag,k=k,B=b,fraction=frac,center=c,alpha=alpha,
              train=rec[f'k{k}_tr'],eval=rec[f'k{k}_ce'],q=rec['q'],lo=rec['lo'+str(k)],hi=rec['hi'+str(k)],
              sd_hash=rec['sd_sha'],weight_hash=a.digest(ws[j],'<f8'),witness_hash=a.digest(v,'i1'),
              p_rows=len(p),t_rows=len(target),p_hash=a.digest(drop(sims['uid'],i,36000)),
              target_hash=a.digest(drop(alt['uid'],i,len(alt['X'])//20)),
              drift_GeV=160*frac*(target.mean()-p.mean()),rho_cov=stats['cov_lower'],
              certified_budget_GeV=160*stats['attainable_lower'],plus_GeV=160*stats['plus_margin'],
              minus_GeV=160*stats['minus_margin'],both=int(stats['both']))
        result.append(dict(row=row,moments=moments))
    return result
def pack():
    rr=[];terms=[];summ=[]
    for c in (180,210):
        for tag in (['R1','R2','R4'] if c==180 else ['R1','R4']):
            for i in range(20):
                z=json.loads((out/'blocks'/f'{c}_{i}_{tag}.json').read_bytes())
                assert z['version']==a.sha(__file__)
                for q in z['data']:
                    r=q['row'];rr.append(r)
                    for key,m in q['moments'].items():
                        terms.append(dict(cut=c,setting=tag,k=r['k'],trial=i,term=key,**m))
            for k in (1,2):
                x=[u for u in rr if (u['cut'],u['setting'],u['k'])==(c,tag,k)]
                assert len(x)==20
                summ.append(dict(cut=c,setting=tag,k=k,n=len(x),positive=sum(u['plus_GeV']>=0 for u in x),
                  negative=sum(u['minus_GeV']>=0 for u in x),both=sum(u['both'] for u in x),
                  smallest_plus_GeV=min(u['plus_GeV'] for u in x),smallest_minus_GeV=min(u['minus_GeV'] for u in x),
                  average_drift_GeV=np.mean([u['drift_GeV'] for u in x])))
    a.table(out/'frozen.csv',rr);a.table(out/'moments.csv',terms);a.table(out/'summary.csv',summ)
    print((out/'summary.csv').read_text())
def main():
    global blocks
    start=time.time()
    for cut in [180,210]:
        pool,blocks=load_pool(cut)
        sims=stack(pool,'sim')
        for tag,role in [('R1','bg'),('R2','alt'),('R4','zw')]:
            if cut==210 and tag=='R2':continue
            alt=stack(pool,role)
            u=np.r_[sims['uid'],alt['uid']]
            assert len(np.unique(u))==len(u)
            for i in range(20):
                dst=out/'blocks'/f'{cut}_{i}_{tag}.json'
                if dst.exists():
                    assert json.loads(dst.read_bytes())['version']==a.sha(__file__)
                    continue
                z=check(cut,i,tag,pool,sims,alt)
                a.emit(dst,dict(version=a.sha(__file__),data=z))
                print(cut,tag,i,round(time.time()-start,1),flush=True)
            del alt
        del pool,sims,blocks
    pack()
if __name__=='__main__':
    with threadpool_limits(1):main()
