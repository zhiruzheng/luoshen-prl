"""Variational tests of the truth discrepancy assumptions. Design 8985568."""
from new_data import *
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import collections,math
d=out/'03'/'radius'
delta=.05/96
comparisons=[(a,b) for a in [180,210] for b in ['bg','ZW180','ZW210']]+[(180,'hardBG'),(180,'A14')]
def source(cut,tag):
    if tag=='P':return cut,'sim'
    if tag=='bg':return cut,'bg'
    if tag=='A14':return 180,'alt'
    if tag=='hardBG':return 210,'bg'
    assert tag in ['ZW180','ZW210']
    return int(tag[-3:]),'zw'
def X(cut,kind,j):
    if kind!='alt':
        v,q=load_group(f'r{j:02d}_{cut}_{kind}')
        return v['X'],v['uid']
    rows=[];ids=[]
    for i in range(4):
        name=f'a{j:02d}_180_alt_{i:02d}'
        filename=fresh/'supplemental'/(name+'.npz')
        marker=load(filename.with_suffix('.json'))
        assert marker['features']==sha(filename) and marker['name']==name
        with np.load(filename,allow_pickle=False) as f:
            good=f['has'][:,:2].all(axis=1)
            rows.append(f['X'][good].astype(float));ids.append(marker['gen']*10000+np.flatnonzero(good))
    return np.concatenate(rows),np.concatenate(ids)
def eb(x,a,b):
    if len(x)<2 or not a<b:raise ValueError('count or bounds')
    assert np.all((x>=a-1e-12)&(x<=b+1e-12))
    v=math.log(2./delta);n=len(x)
    mean=float(x.mean());sd=float(x.std(ddof=1))
    radius=math.sqrt(2*v/n)*sd+7*(b-a)*v/(3*(n-1))
    return mean,max(a,mean-radius),min(b,mean+radius),sd
def evaluate(cut,tag,cap,s,scores,block):
    a,b=1-s+s*.05,1-s+s*cap
    transformed={k:1-s+s*np.exp(np.clip(v,np.log(.05),np.log(cap))) for k,v in scores.items()}
    r=dict(cut=cut,scenario=tag,cap=cap,s=s,block=block,delta=delta)
    z=[]
    def moment(name,x,low,high):
        t=eb(x,low,high)
        z.append(dict(cut=cut,scenario=tag,cap=cap,moment=name,N=len(x),range_lower=low,range_upper=high,
                      mean=t[0],lo=t[1],hi=t[2],sd=t[3],delta=delta))
        return t
    ct=transformed['sub'];pt=transformed['P']
    q=moment('component',ct,a,b)
    qlog=moment('log_component',np.log(ct),math.log(a),math.log(b))
    p=moment('nominal',pt,a,b)
    psq=moment('square_nominal',pt**2,a*a,b*b)
    if s<1:
        bg=transformed['bg'];q0=moment('background',bg,a,b)
        l0=moment('log_background',np.log(bg),math.log(a),math.log(b))
    else:q0=l0=[0.,0.]
    for lab,k,j in [('estimate',0,0),('lower',1,2)]:
        chi=2*((1-s)*q0[k]+s*q[k])-psq[j]-1
        kl=(1-s)*l0[k]+s*qlog[k]-math.log(p[j])
        r['B_'+lab]=math.sqrt(max(0.,chi));r['KL_'+lab]=max(0.,kl)
        r['raw_chi_'+lab]=chi;r['raw_KL_'+lab]=kl
    r.update(above_376=int(r['B_lower']>.376),above_465=int(r['B_lower']>.465),
             above_KL08=int(r['KL_lower']>.08),above_KL0979=int(r['KL_lower']>.0979))
    return r,z
def run():
    result=[];components=[];byblock=[];ids=[]
    for cut,tag in comparisons:
        s=1. if tag in ['A14','bg'] else .15
        groups={'P':source(cut,'P'),'sub':source(cut,tag)}
        if s<1:groups['bg']=source(cut,'bg')
        train=[];train_uid=set()
        for lab in ['P','sub']:
            a=[];b=[]
            for j in range(10):
                x,k=X(*groups[lab],j);a.append(x);b.append(k)
                if sum(map(len,a))>=20000:break
            u=np.concatenate(b)[:20000];w=np.concatenate(a)[:20000]
            assert len(u)==len(set(u))==20000 and not train_uid.intersection(u)
            train_uid.update(u)
            train.append(w)
            ids.append(dict(cut=cut,scenario=tag,role=lab,block='train',N=len(u),order=digest(u),xhash=digest(w,'<f8')))
        clf=HistGradientBoostingClassifier(max_iter=160,learning_rate=.08,max_leaf_nodes=31,l2_regularization=5,
                  min_samples_leaf=40,early_stopping=False,random_state=1156)
        clf.fit(np.vstack(train),np.repeat([0,1],20000))
        vals=collections.defaultdict(list);seen=set(train_uid)
        caps=[5,10] if s==1 else [25,100]
        for j in range(12,20):
            scores={}
            for lab,prefix in groups.items():
                x,u=X(*prefix,j);assert len(set(u))==len(u) and not seen.intersection(u)
                seen.update(u)
                pred=clf.decision_function(x)
                assert np.isfinite(pred).all()
                scores[lab]=pred;vals[lab].append(pred)
                ids.append(dict(cut=cut,scenario=tag,role=lab,block=j,N=len(u),order=digest(u),
                                xhash=digest(x,'<f8'),prediction=digest(pred,'<f8')))
            for cap in caps:
                one,_=evaluate(cut,tag,cap,s,scores,j)
                # Per-block estimates are descriptive. Only the pre-specified
                # aggregate has the simultaneous error allocation.
                byblock.append({p:one[p] for p in ['cut','scenario','cap','s','block','B_estimate','KL_estimate']})
        for cap in caps:
            one,z=evaluate(cut,tag,cap,s,{k:np.concatenate(q) for k,q in vals.items()},'all')
            result.append(one);components+=z
            print(cut,tag,cap,'B bound',round(one['B_lower'],5),'KL bound',round(one['KL_lower'],5),flush=True)
    assert len(result)==16 and len(components)<=96 and len(byblock)==128
    table(d/'holdout.csv',result);table(d/'moments.csv',components);table(d/'block_estimates.csv',byblock);table(d/'ids.csv',ids)
if __name__=='__main__':
    with threadpool_limits(1):run()
