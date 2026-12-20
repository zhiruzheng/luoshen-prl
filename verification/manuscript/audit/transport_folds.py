"""Predeclared disjoint, smaller-budget stress comparisons on the scheduled shard groups."""
from transport_widths import *
from retention import summarize
def sample(by,b):
    z={}
    for key,n in [('pilot',250),('double',1500),('single',1500),('data',750)]:
        s=slice(b*n,(b+1)*n);q=by[key]
        z[key]=dict(X=q['X'][s],Y=q['Y'][:,:,s,:],uid=q['uid'][s])
        shards=(z[key]['uid']//10000)-44000001
        assert np.all(shards//80==b)
    return z
def run(t):
    path=tier(t)
    records=[];public=[];seen=set();index={}
    for calo in [False,True]:
        by=load_channel(t,calo)
        channel='Calo' if calo else 'PF'
        for b in range(t):
            seed=589001+b
            key=sample(by,b)
            x,y,u=stack(key,1);data=key['data'];pilot=key['pilot']
            gen=np.random.default_rng(seed)
            j=np.r_[gen.permutation(1500),1500+gen.permutation(1500)]
            k=gen.permutation(750)
            h,scale,_=L.eval_obs(data['X'].astype(float),'mean_mSD')
            truth=float(h.mean()*scale)
            ids=list(map(int,np.r_[pilot['uid'],u[j],data['uid'][k]]))
            assert len(ids)==len(set(ids))==4000
            hashes=dict(pilot=digest(pilot['uid']),q=digest(data['uid'][k]),q_tr=digest(data['uid'][k[:187]]),
                        q_ce=digest(data['uid'][k[187:]]),mc=digest(u[j]),half=digest(u[j[:1500]]))
            if calo:assert hashes==index[b]
            else:
                assert not seen.intersection(ids)
                seen.update(ids);index[b]=hashes
                public.append(dict(group=b,seed=seed,**hashes))
            for m in ([0] if calo else [0,1,2]):
                sample_pilot=dict(X=pilot['X'],Y=pilot['Y'][m:m+1])
                a,=[z for z in pilot_rows(sample_pilot) if z['obs']=='mean_mSD']
                assert a['n_train']==75 and a['n_eval']==175
                vals=estimate(x[j],y[m][:,j,:],data['Y'][m,0,k],sel=['k1_24k','full_12k','pu_12k'],obslist=['mean_mSD'])
                data_by={z['method']:z for z in vals}
                names=['k1_24k','full_12k','pu_12k']
                widths=[data_by[z]['width'] for z in names]
                ans=summarize(a,*widths)
                for tag,v in zip(['single','full','overlay'],names):
                    q=data_by[v];ans.update({tag+'_'+h:q[h] for h in ['lo','hi','hard_calls','views','data_fit','data_cert']})
                    ans[tag+'_hit']=int(q['lo']<=truth<=q['hi'])
                records.append(dict(group=b,channel=channel,model=m,seed=seed,truth=truth,**ans))
            print(channel,b,'complete',flush=True)
    assert len(seen)==4000*t and len(records)==4*t
    table(path/'small_folds.csv',records);table(path/'small_fold_ids.csv',public)
    results=[]
    for key in ('full','overlay'):
        a=[v for v in records if v['channel']=='PF' and v['model']==0]
        baseline=np.array([v['single']-v[key] for v in a])
        for c,m in [('PF',0),('PF',1),('PF',2),('Calo',0)]:
            g=[v for v in records if v['channel']==c and v['model']==m]
            gains=np.array([v['single']-v[key] for v in g])
            z=gains-baseline
            results.append(dict(channel=c,model=m,method=key,groups=len(g),single=np.mean([v['single'] for v in g]),
                     width=np.mean([v[key] for v in g]),mean_gain=gains.mean(),wins=int(np.sum(gains>0)),increase_vs_nominal=int(np.sum(z>0)),
                     paired_difference=z.mean(),min_difference=z.min(),max_difference=z.max(),
                     difference_se=z.std(ddof=1)/np.sqrt(t) if t>1 else None))
    table(path/'small_fold_summary.csv',results)
    print('verified independent groups',t)
if __name__=='__main__':run(int(sys.argv[1]))
