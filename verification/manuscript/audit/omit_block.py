"""Transport receipts for the affected shard and a leave-one-block-out perturbation."""
from new_data import *
import statistics,collections
dst=out/'03'/'blocks'
def verify():
    lab='r11_180_sim_04'
    original=load(fresh/'nominal'/(lab+'.json'))
    assert original['hepmc_sha256']==original['stream_digest']=='bff321ad3c31875238f2b14396accedf45508bbba30b67091e8cbec6f722e38e'
    assert original['features']==sha(fresh/'nominal'/(lab+'.npz'))
    with np.load(fresh/'nominal'/(lab+'.npz'),allow_pickle=False) as f:used=dict(f)
    ids=[];allviews=[]
    for label in ['disjoint_readers','second_replay']:
        folder=fresh/'recovery'
        if label=='second_replay':folder/='confirmation'
        values=[]
        for i in range(2):
            p=folder/(lab+f'_read{i}.npz')
            rec=load(p.with_suffix('.json'))
            assert rec['view']==i and rec['source']==original['hepmc_sha256'] and rec['truth']==original['particles']
            assert rec['card']==original['card_hashes'][i] and rec['seed']==original['detector'][i]
            assert sha(p)==rec['features']
            with np.load(p,allow_pickle=False) as f:z=f['z'];pt=f['ptHat']
            assert z.shape==(3000,2,9) and np.array_equal(pt,used['ptHat']) and np.isfinite(z).all()
            assert np.array_equal(z[:,0,1:7],used['X']) and np.array_equal(z[:,1,1:7],used[['Y','Y2'][i]])
            old=used['has'][:,1] if i==0 else used['has2']
            assert np.array_equal(z[:,1,0],old)
            values.append(z)
            ids.append(dict(attempt=label,**rec,entries=len(z),full_array=digest(z,'<f4')))
        assert np.array_equal(values[0][:,0],values[1][:,0])
        allviews.append(values)
    assert all(np.array_equal(a,b) for a,b in zip(*allviews))
    table(dst/'retry_checks.csv',ids)
    emit(dst/'retry_affected_shard.json',dict(used=original,exact_views=2,rows_each=3000,compared_fields_per_row=18,
            keep_accounting='Accepted calls only. Diagnostic reruns and aborted processes are separate.'))
    print('Both 3,000-row views exactly repeat. Transit hashes and truth orders agree.')
def compare():
    from fresh_runs import R,ucb
    q=collections.defaultdict(list)
    for row in read(dst/'mass_intervals.csv'):
        q[row['cut'],row['scenario']].append(row)
    mass=[];h={}
    for (c,r),g in sorted(q.items()):
        assert sorted(int(k['trial']) for k in g)==list(range(20))
        for omit in [None]+list(range(20)):
            rows=[k for k in g if int(k['trial'])!=omit]
            a=statistics.mean(float(k['w_k1']) for k in rows)
            b=statistics.mean(float(k['w_k2']) for k in rows)
            trials=len(rows)
            mass.append(dict(cut=c,scenario=r,omit=omit,n=trials,single=a,paired=b,ratio=b/a,mean_gain=a-b,
                    wins=sum(int(k['win']) for k in rows),hit_single=sum(int(k['covered1']) for k in rows),
                    hit_paired=sum(int(k['covered2']) for k in rows)))
    table(dst/'mass_drop_one.csv',mass)
    w=collections.defaultdict(list)
    for row in read(dst/'W_trials.csv'):
        w[int(row['cut']),row['scenario'],int(row['tab'])].append(row)
    base={};digests=[]
    for ref in read(dst/'references.csv'):
        c,t=int(ref['cut']),int(ref['tab'])
        r=[]
        for j in range(20):
            if j==11:continue
            x,_=load_group(f'r{j:02d}_{c}_ref')
            r.extend(R.H(x['X'],t))
        r=np.asarray(r)
        sd=int(ref['seed'])
        lo=1-ucb(1-r,1.,.005,sd);hi=ucb(r,1.,.005,sd)
        assert 0<=lo<=hi<=1
        base[c,t]=dict(ref_reduced_pool=r.mean(),common=float(ref['reference']) if c==180 else r.mean(),lo=lo,hi=hi)
    result=[]
    for (c,v,t),g in sorted(w.items()):
        assert len(g)==20
        g=[r for r in g if int(r['trial'])!=11]
        assert len(g)==19
        a=base[c,t]
        mean=lambda name:statistics.mean(float(x[name]) for x in g)
        result.append(dict(cut=c,scenario=v,tab=t,n=19,omitted=11,**a,margin=mean('margin'),width=mean('width'),
              common_margin=mean('lower')-a['common'],per_block=sum(int(z['exclude']) for z in g),
              fixed=sum(float(z['lower'])>a['common'] or float(z['upper'])<a['common'] for z in g),
              joint=sum(int(z['joint_exclude']) for z in g),
              pooled_joint=sum(float(z['lower04'])>a['hi'] or float(z['upper04'])<a['lo'] for z in g)))
    table(dst/'W_drop_11.csv',result);print('omission records',len(mass),len(result))
if __name__=='__main__':
    verify()
    if 'receipt' not in sys.argv:compare()
