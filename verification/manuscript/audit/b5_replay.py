"""Recover the actual 100-resample analysis, separate from S4 and S14.
Use only the pinned numerical worker and aggregation, never the historical orchestration.
All five input arrays stay in memory. Persist hashes and new predictions separately.
"""
from lab import *
import ast,argparse,time
from scipy.stats import t as sp_t
import witness_blocks as W
import inpac_certifier_core as core
dst=out/'04'/'B5'
src=old/'run_b5_shards.py'
ar=data('p0_p1_p2_ult_audit')
ref=ar['block5_omnifold_100boot']
assert sha(src)=='ab2a572f6f7e2715a84037f0bb65ba8ab5244d3baad254118ada78f17f985017'
assert sha(core.__file__)=='7a94542de65022128842d8d5f7147ace56dc32173328dd265d4fdb4b62697a40'
bins=np.array([0.,20.,28.,36.,44.,52.,62.,72.,84.,98.,180.])
roles=['r4','wb_pt_p','wb_pt_m','wb_ucb_p','wb_ucb_m']
def materials():
    a=get('nom_monash_k2')
    x,y,z=[a[name] for name in ['X','Y1','Y2']]
    tr=np.random.default_rng(20261217).permutation(len(x))
    idx,ide=tr[:24000],tr[24000:]
    score=W.apply(W.get_model(),x[ide],y[ide])
    c=ar['block1_witness_audit']['by_radius']['B_0.465']
    sam=np.random.default_rng(1041)
    order=sam.permutation(len(ide));u=len(ide)//2
    records={};bundles={}
    def put(k,obs,sim,Yd,Xs,Ys,Hs,ep):
        n=len(obs)
        assert len(Xs)==len(Ys)==len(Hs)==len(sim)
        records[k]=dict(name=k,obs=digest(obs),obs_unique=len(np.unique(obs)),mc=digest(sim),target_n=n,mc_n=len(sim),
                        epochs=ep,iterations=6,n_boot=100,boot_shards=10,**{nm:digest(v,'<f8') for nm,v in zip(['Yd','Xs','Ys','Hs'],[Yd,Xs,Ys,Hs])})
        bundles[k]=dict(Yd=Yd,Xs=Xs,Ys=Ys,Hs=Hs)
    for label,g in [('pt','point_calibrated_SplitB'),('ucb','SplitA_frozen_UCB99_boot')]:
        for s,sig in [('p',1),('m',-1)]:
            wt=np.exp(sig*c[g]['c']*score);wt/=wt.sum()
            pick_=np.concatenate([sam.choice(j,6000,True,wt[j]/wt[j].sum()) for j in (order[:u],order[u:])])
            assert not np.intersect1d(ide[pick_],idx).size
            put('wb_'+label+'_'+s,ide[pick_],idx,z[ide[pick_]],x[idx],y[idx],x[idx,:1],12)
    b=get('obs_closure_monash');w=get('obs_zw_signal')
    r=np.random.default_rng(9100)
    ids=r.permutation(len(x))[:32000]
    bg=r.choice(len(b['Y']),10200,False);sg=r.choice(len(w['Y']),1800,False)
    perm=r.permutation(12000)
    uid=np.r_[bg,300000+sg][perm]
    def mix_(key):return np.vstack([b[key][bg],w[key][sg]])[perm]
    def functionals(A):
        m=A[:,0]
        return np.c_[np.eye(10)[np.searchsorted(bins[1:10],m,'right')],m,(m>=68)&(m<=92)]
    truth=functionals(mix_('X')).mean(0)
    assert np.isclose(truth[11],ref['r4_100boot']['W_win_true'],rtol=0,atol=1.e-15)
    put('r4',uid,ids,mix_('Y'),x[ids],y[ids],functionals(x[ids]),14)
    records['r4'].update(seed=9100,n_W=(uid>=300000).sum(),W_train=(uid[:9000]>=300000).sum(),W_truth=truth[11])
    o=read(out/'04'/'matched_ids.csv')
    assert all(d['mc']!=records['r4']['mc'] and d['obs']!=records['r4']['obs'] for d in o)
    return records,bundles,truth
def numerical_worker(d):
    body=src.read_text(encoding='utf8')
    x=next(a for a in ast.parse(body).body if isinstance(a,ast.FunctionDef) and a.name=='_run_raw_shard')
    # The sole change is binding the dataset in memory in place of loading a transient file.
    hits=[s for s in x.body if isinstance(s,ast.Assign) and isinstance(s.value,ast.Call) and ast.unparse(s.value.func)=='np.load']
    assert len(hits)==1 and ast.unparse(hits[0].targets[0])=='d'
    hits[0].value=ast.parse("datasets[key]",mode='eval').body
    codeobj=compile(ast.fix_missing_locations(ast.Module(body=[x],type_ignores=[])),'<pinned_100boot_worker>','exec')
    ns=dict(np=np,datasets=d)
    exec(codeobj,ns)
    return ns['_run_raw_shard']
def task(seed,k,j):return (k,j,10,j==0,14 if k=='r4' else 12,seed)
def compare(k,rep):
    result=[]
    def walk(a,b,prefix):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for key in a:walk(a[key],b[key],prefix+'.'+key)
        elif isinstance(a,list):
            assert len(a)==len(b)
            for i,val in enumerate(a):walk(val,b[i],prefix+'.'+str(i))
        else:
            result.append(dict(field=prefix,archive=a,replay=b,abs_error=abs(float(a)-float(b))))
    walk(ref[k],rep,k)
    return result
def collect(records,truth):
    pts={};boots={};saved=[]
    for k in roles:
        boots[k]=[]
        for j in range(10):
            f=dst/'refits'/f'{k}_{j}.json'
            if not f.is_file():break
            q=load(f);assert q['data']==records[k] and len(q['est'])==10+int(j==0)
            if j==0:pts[k]=np.array(q['est'][0])
            boots[k].extend(q['est'][-10:])
            for a,r in enumerate(q['est']):
                saved.append(dict(key=k,shard=j,seed=q['job'][-1],row=a,point=int(j==0 and a==0),**{f'v{i}':v for i,v in enumerate(r)}))
    if len(boots['r4'])<100:return
    assert len(boots['r4'])==100
    body=src.read_text(encoding='utf8')
    start=body.index('    def summ_1d(k):')
    end=body.index('    rep["block5_omnifold_100boot"]')
    import textwrap
    snippet=textwrap.dedent(body[start:end])
    ns=dict(np=np,pts=pts,boots=boots,sp_t=sp_t,th_r4=truth,BIN_EDGES=bins)
    full=all(len(boots[k])==100 for k in roles)
    if not full:
        snippet=snippet[:snippet.index('b5 = {')]+'b5 = {\n'+snippet[snippet.index('    "r4_100boot": {'):]
    exec(compile(snippet,'<pinned_100boot_aggregate>','exec'),ns)
    results=ns['b5']
    errors=[v for k,u in results.items() for v in compare(k,u)]
    suffix='' if full else '_r4'
    table(dst/f'refits{suffix}.csv',saved)
    table(dst/f'comparison{suffix}.csv',errors)
    emit(dst/f'rebuilt{suffix}.json',results)
    print('compared',len(errors),'archive',ref['r4_100boot']['W1_GeV'],'replay',results['r4_100boot']['W1_GeV'],'max abs diff',max(z['abs_error'] for z in errors),flush=True)
def run(todo):
    records,sets,truth=materials()
    table(dst/'samples.csv',[records[k] for k in roles])
    emit(dst/'source.json',dict(source=sha(src),core=sha(core.__file__),archive=sha(release/'results/real_cpp_p0_p1_p2_ult_audit.json'),
         worker='_run_raw_shard',r4_truth=truth,other_script_3_trials=False))
    run_one=numerical_worker(sets)
    print('B5 truth',truth[11],'inputs',len(records),flush=True)
    for k in todo:
        assert k in roles
        for j in range(10):
            file_=dst/'refits'/f'{k}_{j}.json'
            job=task(10000+97*j+sum(map(ord,k))%500,k,j)
            if file_.is_file():
                q=load(file_);assert q['job']==list(job) and q['data']==records[k]
                continue
            start=time.time()
            key,inc,est=run_one(job)
            assert (key,inc)==(k,j==0) and len(est)==10+int(j==0)
            assert np.isfinite(est).all()
            emit(file_,dict(job=job,est=est,data=records[k],source=sha(src),core=sha(core.__file__)))
            print(k,j,round(time.time()-start,1),flush=True)
        if k=='r4':collect(records,truth)
    collect(records,truth)
if __name__=='__main__':
    choices=sys.argv[1:]
    run([] if choices==['inputs'] else choices or roles)
