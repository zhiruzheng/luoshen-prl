"""Disjoint, direct validation of the specified tilts and score tests (design 5a4adc4)."""
from new_data import *
import witness_blocks as W
from threadpoolctl import threadpool_limits
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
import time,math,sys
where=out/'witness'/'confirmation'
DELTA=.05/12
B=.465
gamma=1+B*B
def cohort(model):
    plan=code/'confirmation.jobs'
    assert sha(plan)=='c4da569c589fd80d67a588b27810d76e6d7ddb718273acbb7a12a868857f10f2'
    assert plan.read_bytes()==(out/'plans/confirmation.jobs').read_bytes()
    done=set();hashes=set();data=[];notes=[];previous=set()
    for f in ['variation.jobs','independent.jobs','r2.jobs']:
        for row in (out/'plans'/f).read_text().splitlines():
            p=row.split();previous.update(int(p[q]) for q in (3,4,7))
    for i,line in enumerate(plan.read_text().splitlines()):
        k=line.split()[0]
        p=fresh/'confirmation'/(k+'.npz');m=load(p.with_suffix('.json'))
        assert m['command']==line and m['features']==sha(p) and m['calls']==6000
        assert list(map(float,m['actual_cut']))==[180.,66.,116.]
        seeds=[m['gen'],*m['detector']];assert seeds==[14000001+i,24000001+i,34000001+i]
        assert not done.intersection(seeds) and not previous.intersection(seeds)
        assert m['hepmc_sha256'] not in hashes
        hashes.add(m['hepmc_sha256']);done.update(seeds)
        with np.load(p,allow_pickle=False) as f:
            assert f['X'].shape==(3000,6)
            ok=f['has'][:,:2].all(axis=1)&f['has2']
            assert ok.sum()==m['kept']
            x,y,z=[f[q][ok].astype(float) for q in ['X','Y','Y2']]
        uid=m['gen']*10000+np.flatnonzero(ok)
        h=np.clip(x[:,0],0,160)/160
        data.append((h,W.apply(model,x,y),W.apply(model,x,z),z,uid,np.repeat(i,len(h))))
        notes.append(m)
    assert len(data)==60 and len(done)==180
    table(where/'new_shards.csv',notes)
    return tuple(np.concatenate(y) for y in zip(*data))
def score(a,b,m):
    return a*b-gamma*m*(a+b)+gamma*m*m
def radius(te,tr,c,sg,tilt,side,per_shard,fits):
    # Fit m and one stake on previous data. No variable from te enters
    # this part of the calculation, including the deterministic range.
    p,q,v,_=W.response(tr[1],tr[2],c,sg);m=float(v.mean())
    assert np.exp(-7*c)<=m<=1
    limit=[float(np.exp(-7*c)),1.]
    cap=max(score(a,b,m) for a in limit for b in limit)
    assert cap>0
    candidates=np.arange(1,129)*(.95/(128*cap))
    train_score=score(p,q,m)
    assert np.max(train_score)<=cap+1.e-12
    best=int(np.argmax([np.log1p(-b*train_score).sum() for b in candidates]))
    stakes=[candidates[best]]+[v/cap for v in [1/64,1/32,1/16,1/8,1/4,1/2,.95]]
    budget=np.array([.5]+[.5/7]*7)
    # Independent evaluation.
    h=te[0];a,b,w,D=W.response(te[1],te[2],c,sg)
    u=score(a,b,m);assert np.max(u)<=cap+1.e-12
    x=h if sg==1 else 1-h
    estimate=float(w@h/w.sum())
    edge=W.ratio_lower(w,x,DELTA)
    signed=160*(edge if sg==1 else 1-edge)
    logs=np.zeros(len(stakes));total=0.
    for j in range(60):
        ix=te[5]==j
        z=[float(np.log1p(-s*u[ix]).sum()) for s in stakes]
        v=float(np.log1p(.95*w[ix]*(x[ix]-edge)).sum());logs+=z;total+=v
        per_shard.append(dict(tilt=tilt,sign=side,shard=j,n=int(ix.sum()),mass_sum=float(h[ix]@w[ix]),sum_w=float(w[ix].sum()),
          ww=float(a[ix]@b[ix]),sum_U=float(u[ix].sum()),min_U=float(u[ix].min()),max_U=float(u[ix].max()),
          log_mean=v,**{f'logK_{i}':val for i,val in enumerate(z)}))
    logE=float(logsumexp(logs+np.log(budget)))
    assert abs(total+math.log(DELTA))<1.e-5
    for i,s in enumerate(stakes):
        fits.append(dict(tilt=tilt,sign=side,stake_id=i,b=s,cap=cap,initial=budget[i],full_logK=logs[i]))
    return dict(tilt=tilt,sign=side,n=len(h),c=c,m=m,gamma=gamma,best_grid=best+1,max_U=cap,mean_U=float(u.mean()),
            empirical_B=D,logE=logE,threshold=-math.log(DELTA),membership=int(logE>=-math.log(DELTA)),estimate_GeV=160*estimate,
            mean_limit=signed,mean_logK=total,delta=DELTA)
def permute(a,b,seed):
    assert len(a)==len(b)
    n=len(a)
    vals=np.r_[a,b];vals=vals-vals.mean()
    orig=float(a.mean()-b.mean())
    obs=abs(orig)
    rng=np.random.default_rng(seed)
    count=0;num=19999
    for _ in range(num):
        order=rng.permutation(2*n)
        f=abs(float(vals[order[:n]].mean()-vals[order[n:]].mean()))
        count+=int(f+1.e-13>=obs)
    return orig,count,num,(1+count)/(num+1)
def sample_test(te,tilt,j,k,c,t,predictor):
    h,z,_,measured,ids,shards=te
    test=['MLP','truth_mass_control'][k]
    scorevals=measured[:,0] if k else predictor
    idx=[];total=[];seeds=[]
    for l,s in enumerate([1,-1]):
        ix=np.flatnonzero(shards<30 if l==0 else shards>=30)
        if k:prob=np.exp(t*(h[ix]-1)) if s==1 else np.exp(-t*h[ix])
        else:prob=np.exp(c*(s*z[ix]-3.5))
        sd=791200+20*j+2*k+l;seeds.append(sd)
        assert np.min(prob)>0 and np.max(prob)<=1
        take=ix[np.random.default_rng(sd).random(len(ix))<prob]
        total.append(len(take));idx.append(take)
    n=min(12000,*total)
    assert n>1
    pos,neg=[x[:n] for x in idx]
    assert not np.intersect1d(ids[pos],ids[neg]).size and len(np.unique(ids[np.r_[pos,neg]]))==2*n
    a=scorevals[pos];b=scorevals[neg]
    ps=937100+20*j+2*k
    diff,count,R,pval=permute(a,b,ps)
    auc=roc_auc_score(np.r_[np.ones(n),np.zeros(n)],np.r_[a,b])
    return dict(tilt=tilt,test=test,n_each=n,pass_plus=total[0],pass_minus=total[1],uniform_plus=seeds[0],uniform_minus=seeds[1],
        plus=digest(ids[pos]),minus=digest(ids[neg]),overlap=0,truth_gap_GeV=160*float(h[pos].mean()-h[neg].mean()),
        reco_gap_GeV=measured[pos,0].mean()-measured[neg,0].mean(),difference=diff,auc=auc,permutation_seed=ps,
        extreme=count,randomizations=R,p_value=pval,delta=DELTA,reject=int(pval<=DELTA))
def main():
    start=time.time()
    model=W.get_model()
    tr=W.cohort(180,range(10,13),model);va=W.cohort(180,range(13,18),model)
    te=cohort(model);v=load(out/'witness/fixed_split_180.json')
    assert digest(tr[4])==v['train'] and digest(va[4])==v['test']
    assert not np.intersect1d(np.r_[tr[4],va[4]],te[4]).size
    saved=read(out/'witness/critics_180.csv');posterior=read(out/'witness/population_180.csv')
    detail=[];caps=[];gaps=[];samples=[];stakes=[]
    print('Loaded',len(te[0]),'new pairs',flush=True)
    for j,(label,c) in enumerate(W.targets.items()):
        r=next(z for z in posterior if z['tilt']==label)
        t=float(r['control_strength'])
        # Only training blocks 10-12 determine the critic. Check the original
        # out-of-sample score again before using the new measurements.
        p=W.response(tr[1],tr[2],c,1)[0];q=W.response(tr[1],tr[2],c,-1)[0]
        test=np.vstack([va[3],te[3]])
        lp=lm=None
        for method,score_,epochs,warn in W.critics(tr[3],p/p.mean()-q/q.mean(),test):
            if method=='mlp':lp=score_[:len(va[0])];lm=score_[len(va[0]):];break
        assert lm is not None and np.isfinite(lm).all()
        check=W.assess('mlp',lp,W.response(va[1],va[2],c,1)[0],W.response(va[1],va[2],c,-1)[0])
        prior=next(a for a in saved if a['tilt']==label and a['score']=='mlp')
        assert abs(float(prior['auc'])-check['auc'])<1.e-9
        sign_rows=[radius(te,tr,c,sg,label,s,detail,stakes) for sg,s in [(1,'plus'),(-1,'minus')]]
        caps+=sign_rows;a,b=sign_rows
        gap=dict(tilt=label,c=c,n=len(te[0]),gap=a['estimate_GeV']-b['estimate_GeV'],lower=a['mean_limit']-b['mean_limit'],
            B=B,confirm_both=min(a['membership'],b['membership']),pilot_auc_match=check['auc'],epochs=epochs,warning=warn)
        gaps.append(gap)
        print('fresh radius check',label,gap,flush=True)
        for k in (0,1):
            u=sample_test(te,label,j,k,c,t,lm);samples.append(u)
            print(label,u['test'],u['n_each'],u['auc'],u['p_value'],round(time.time()-start,1),flush=True)
    table(where/'gap.csv',gaps);table(where/'moment.csv',caps);table(where/'stakes.csv',stakes)
    table(where/'per_shard.csv',detail);table(where/'direct_tests.csv',samples)
if __name__=='__main__':
    with threadpool_limits(1):main()
