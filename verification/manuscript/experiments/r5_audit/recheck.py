"""Independent cache replay with event-role audit, frozen 0.65 cap and two fixed alpha levels."""
import sys,csv,json,hashlib
from pathlib import Path
from data import *
from templates import design,compare
from threadpoolctl import threadpool_limits
def run(cache,dest):
    dest.mkdir(exist_ok=True)
    p,q,audit=inputs(cache)
    ref=json.loads(Path('baseline/template_reference.json').read_bytes())
    require(audit['hash']==ref['inputs'],'input changed')
    rows=[];folds=[];maxdiff=0
    for det in ('pf','calo'):
        for mu in (0,40,140,200):
            k=det[0]+str(mu)+'_'
            pool=set()
            for trial in range(20):
                rng=np.random.default_rng(330000+1000*mu+(500 if det=='calo' else 0)+137*trial)
                i=rng.permutation(np.arange(2000,len(p['X'])))[:24000]
                j=rng.choice(len(q['X']),6000,replace=False)
                lock=i[:2000]
                prior=len(pool.intersection(lock))
                pool.update(lock)
                def D(a,key,ix):
                    return design(a[k+key][ix].astype(float),a[k+key+'_has'][ix])
                N=D(p,'1',i); R=D(p,'2' if mu==0 else 'ind',i[:12000])
                E=D(p,'j',lock); Q=D(q,'j',j)
                for pair in (False,True):
                    count=12000 if pair else 24000
                    tr=i[2000:count//4];cert=i[count//4:count]
                    require(len(set(i))==24000 and len(set(j))==6000 and i.min()>=2000,'fold range')
                    overlaps=[len(np.intersect1d(x,y)) for x,y in
                              ((lock,tr),(lock,cert),(tr,cert),(j[:1500],j[1500:]))]
                    require(max(overlaps)==0,'fold overlap')
                    folds.append(dict(view=det,mu=mu,k=int(pair)+1,trial=trial,
                                      calibration=len(lock),train=len(tr),cert=len(cert),target_train=1500,
                                      target_cert=4500,cal_train=overlaps[0],cal_cert=overlaps[1],
                                      train_cert=overlaps[2],target_overlap=overlaps[3],
                                      old_W2_cal_in_train=len(np.intersect1d(lock,i[:count//4])),
                                      cal_seen_in_prior_trials=prior,cumulative_cal=len(pool),
                                      nominal_order=hashlib.sha256(i[:count].astype('<i8').tobytes()).hexdigest(),
                                      target_order=hashlib.sha256(j.astype('<i8').tobytes()).hexdigest()))
                    for col,obs in ((3,'mean_mSD'),(0,'mean_mass')):
                        h=p['X'][i[:count],col].astype(float).clip(0,160)/160
                        res=compare(h,(N[:count],R if pair else None,Q,[E]),pair)
                        truth=q['X'][:,col].astype(float).clip(0,160).mean()
                        key=f'{det}/{mu}/{obs}/{int(pair)+1}/{trial}'
                        for alpha,val in res.items():
                            if alpha==.04:
                                old=ref['endpoints'][key]
                                diff=max(abs(v-old[b]) for v,b in ((val['lo'],0),(val['hi'],1)))
                                maxdiff=max(diff,maxdiff)
                                require(diff<1.e-8,'endpoint mismatch '+key)
                            rows.append(dict(view=det,mu=mu,k=int(pair)+1,trial=trial,obs=obs,alpha=alpha,
                                       truth=truth,covered=int(val['lo']<=truth<=val['hi']),**val))
            print(det,mu,len(pool),maxdiff,flush=True)
    for file,data in [('templates',rows),('splits',folds)]:
        with (dest/(file+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader();w.writerows(data)
    (dest/'audit_templates.json').write_text(json.dumps(dict(max_endpoint_diff=maxdiff,
             compared=len(rows)//2,folds=len(folds),inputs=audit),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):run(Path(sys.argv[1]),Path(sys.argv[2]))
