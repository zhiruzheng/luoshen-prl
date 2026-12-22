"""Read-only, block-matched W checks. Requires the privately held confirm32 feature shards.
Uses the functions from the parent tree in memory. All outputs go to --out.
"""
import os
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
import csv, sys, inspect, hashlib, argparse, json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[3]
os.environ['LS_SHIP']=str(root)
record=root/'followup/confirmation/records/w'
sys.path.insert(0,str(root/'followup/confirmation/analysis'))
import confirm as C
w=C.w
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert __debug__ and sha(C.__file__)=='65324e6f1e6964eb9ee7856f03fa4da796456f941b6ea989f360592a7f6e9d97'
assert sha(w.__file__)=='313bafd452e52c6f43c1557a26bb6e16637266ccc4efd17c3edf11f46a204a80'
assert sha(w.core.__file__)=='fb75cf51b990c7b14b4558d39444646c0439267e8d3ed37f43840d934575fe9b'
shards={r['name']:r for r in w.rows(record/'shards.csv')}
assert len(shards)==640
snap={(int(r['trial']),r['hypothesis'],r['method']):r for r in w.rows(record/'rows.csv')}
load0,index0,fit0=w.load_shards,w.index,w.analyze
union=np.union1d(np.geomspace(.015,4.5,18),np.geomspace(.02,5.,18))
assert len(union)==36
def extra(x):
    """Save both signed caps, proposal support and log sums, without disclosing event vectors."""
    s,t,eta=float(x['s']),float(x['t']),float(x['eta'])
    lo,hi=x['g_lo'],x['g_hi']
    l=(0-hi if s>0 else lo-1)-t
    u=(1-lo if s>0 else hi)-t
    out=dict(t=t,eta=eta,g_lo=lo,g_hi=hi,z_lo=l,z_hi=u,
             c_s=x['c_S'],c_q=x['c_Q'],cap_s=x['M_S'],cap_q=x['M_Gs'],
             delta=x['delta'],groups=x['m'],nq=x['nQ'],nominal_D=x['D'],
             max_s=max(x['S_ce']),max_q=max(x['G_obs_ce']))
    if 'mh_ce' in x:
        a=s*(x['h_cert']-x['mh_ce'])-t
        assert x['m_bounds_by_h'] is None and (a>=l-1e-10).all() and (a<=u+1e-10).all()
        L=w.core.huber_exact_local_curvature(a,l,u,eta,0.,np.inf)
        theory=np.full_like(a,1/eta)
        idx=a<=0
        theory[idx]=0. if u<=0 else (u/(u-a[idx]))**2/eta
        np.testing.assert_allclose(L,theory,rtol=1e-10,atol=1e-12)
        out.update(prop_min=a.min(),prop_max=a.max(),L_min=L.min(),L_max=L.max(),
                   proposal_n=int(.6*len(x['h_tr'])),tuning_n=len(x['h_tv']))
    else:out.update(proposal_n=0,tuning_n=len(x['h_tr']))
    return out
def replace(src,a,b):
    assert src.count(a)==1,(a,src.count(a))
    return src.replace(a,b)
def instrument(fn,grid):
    # The archived wrapper already intercepts the signed endpoints. Only add diagnostics
    # and, for the union arm, replace the loop over candidate multipliers.
    s=inspect.getsource(w.certifier)
    if grid:
        old='np.geomspace(0.015, 4.5, 18)' if fn is w.core.certify_unified_k2 else 'np.geomspace(0.02, 5.0, 18)'
        s=replace(s,'src=inspect.getsource(fn);',f"src=replace(inspect.getsource(fn),'{old}','common_grid');")
    s=replace(s,"env=dict(fn.__globals__)","env=dict(fn.__globals__,common_grid=union)")
    s=replace(s,"plain=x['U_raw'],**new","plain=x['U_raw'],**new,**extra(x)")
    env=dict(w.__dict__,union=union,replace=replace,extra=extra)
    exec(s,env)
    return env['certifier'](fn)
pair_0,pair_u=[instrument(w.core.certify_unified_k2,g) for g in (False,True)]
one_0,one_u=[instrument(w.core.certify_archival_s1_coupled,g) for g in (False,True)]
def single_only():
    # The single and split FLCI arms never see a second response in this version.
    s=inspect.getsource(fit0)
    s=replace(s,"x,y,z=sim['X'],sim['Y'],sim['Y2']","x,y=sim['X'],sim['Y']")
    s=replace(s,"x.shape==y.shape==z.shape==","x.shape==y.shape==")
    s=s[:s.index('        two=tensor(2);')]+"        one=tensor(1);prior='chi2_nonneg'\n    zeros=np.zeros(9000);zerot=np.zeros(3000)\n"+s[s.index('    a,b,_,_,gt,gc,settings,key,pen=one'):]
    s=replace(s,"('k2',p,key2,pen2),","")
    s=replace(s,'V=features(z[:n]) if k==2 else U','V=U')
    s=replace(s,'features(z[n:n+m])@coef if k==2 else None','None')
    assert 'Y2' not in s
    env=dict(w.__dict__,single=one_0)
    exec(s,env)
    return env['analyze']
solo=single_only()
env=dict(C.__dict__)
exec(replace(inspect.getsource(C.batch),'len(rows)==6 and len(sides)==10','len(rows)==4 and len(sides)==6'),env)
batch_single=env['batch']
def inputs(i):
    raw=[];fail=[]
    for nm in C.source:
        if not nm.startswith(f'c{i}_sim_'):continue
        sh=shards[nm];assert sh['command']==C.source[nm]['command']
        file=C.root/(nm+'.npz')
        assert sha(file)==sh['features']
        with np.load(file,allow_pickle=False) as z:
            truth,first=z['has'][:,:2].T
            second=z['has2']
            assert len(first)==int(sh['n'])
            bad=np.flatnonzero(~(truth&first&second))
            assert ' '.join(map(str,bad))==sh['failed_indices']
            for k in bad:
                fail.append(dict(trial=i,shard=nm,row=int(k),truth=int(truth[k]),first=int(first[k]),second=int(second[k])))
            raw.append(dict(uid=int(sh['gen'])*10000+np.arange(len(first)),X=z['X'].astype('f8'),Y=z['Y'].astype('f8'),truth=truth,first=first,second=second))
    v={k:np.concatenate([z[k] for z in raw]) for k in raw[0]}
    assert len(v['uid'])==36000 and len(set(v['uid']))==36000
    return v,fail
def compute(i):
    with threadpool_limits(1):
        return run(i)
def run(i):
    C.root=Path(os.environ['LS_RAW'])
    env['root']=C.root
    raw,fail=inputs(i)
    first=raw['truth']&raw['first'];both=first&raw['second']
    fi,bi=[np.flatnonzero(mask) for mask in (first,both)]
    assert np.array_equal(fi[:2000],bi[:2000])
    cal=int(fi[1999]+1)
    block=load0(C.root,f'c{i}_sim_',C.source)
    assert np.array_equal(block['uid'],raw['uid'][bi])
    firstpool={k:raw[k][fi] for k in ('X','Y','uid')}
    targets={}
    def loader(folder,prefix,source):
        if prefix.endswith('_sim_'):
            return chosen
        if prefix not in targets:
            for n in source:
                if n.startswith(prefix):assert sha(folder/(n+'.npz'))==shards[n]['features']
            targets[prefix]=load0(folder,prefix,source)
        return targets[prefix]
    w.load_shards=loader
    w.index=index0;w.analyze=fit0
    chosen=block
    # Hold the exact arrays fed into the original certifiers fixed. No second training pass.
    extra_runs=[]
    def save_union(base,alt,method):
        def wrapper(*args,**kw):
            ref=base(*args,**kw)
            result=alt(*args,**kw)
            extra_runs.append((method,result))
            return ref
        return wrapper
    w.paired=save_union(pair_0,pair_u,'k2');w.single=save_union(one_0,one_u,'k1')
    primary,sp=C.batch(i)
    for row in primary:
        old=snap[i,row['hypothesis'],row['method']]
        for k in ('coef_sha','sim_train','sim_eval','scale_ids','q_train','q_eval','q_strata','scale_sha','ref_sha'):assert row[k]==old[k],k
        for k in ('lo','hi','truth','width','margin','refhi','reflo'):assert abs(float(old[k])-float(row[k]))<1e-11,k
    rows=[];sides=[]
    def add(tag,rs):
        for row in rs:
            rows.append(dict(design=tag,**row))
    add('primary',primary)
    sides.extend(dict(grid='primary',**r) for r in sp if r['method']!='split_flci')
    records=[r for r in primary if r['method']!='split_flci']
    assert len(extra_runs)==len(records)==4
    for x,(method,(lo,hi,plainlo,plainhi,params)) in zip(records,extra_runs):
        assert method==x['method'] and 0<=lo<=hi<=1
        v=dict(x)
        v.update(lo=lo,hi=hi,width=hi-lo,midpoint_error=(lo+hi)/2-x['truth'],plain_lo=plainlo,plain_hi=plainhi,
                 margin=lo-x['refhi'],upper_gap=hi-x['reflo'],up=int(lo>x['refhi']),down=int(hi<x['reflo']),
                 excluded=int(lo>x['refhi'] or hi<x['reflo']),sample_contains=int(lo<=x['truth']<=hi),
                 joint_width=hi-lo+x['refhi']-x['reflo'])
        add('union',[v])
        for side,param in params.items():
            sides.append(dict(grid='union',trial=i,cut=210,score=7,hypothesis=x['hypothesis'],method=method,side=side,**param))
    # Filter first, then use the release permutation for the available length.
    w.single=one_0; w.paired=pair_0;w.analyze=solo
    chosen=firstpool
    add('first_only',batch_single(i)[0])
    # Isolate eligibility from reordering. Draw priorities before applying either mask.
    seed=55000+211*i
    order=np.random.default_rng(seed).permutation(36000)
    order=order[order>=cal]
    def ordered(mask,ids):
        ok=mask[order]
        keep=order[ok][:32000]
        rank=np.searchsorted(ids[2000:],keep)
        assert np.array_equal(ids[2000:][rank],keep)
        def get(n,j,t):
            assert j==i and t==7 and n==len(ids)-2000
            return rank,None,seed
        pos=np.flatnonzero(ok)+1
        return get,keep,int(pos[31999]),int(pos[15999])
    w.index,io,n0,m0=ordered(both,bi)
    chosen=block;w.analyze=fit0
    add('priority_both',C.batch(i)[0])
    w.index,inew,n1,m1=ordered(first,fi)
    chosen=firstpool;w.analyze=solo
    add('priority_first',batch_single(i)[0])
    for r in rows:
        o=snap[i,r['hypothesis'],r['method']]
        for k in ['q_train','q_eval','q_strata','ref_sha','scale_ids','scale_sha']:assert o[k]==r[k],(i,r['design'],k,o[k],r[k])
    def release_ids(u):return u[2000:][index0(len(u)-2000,i,7)[0]]
    ob,of=release_ids(bi),release_ids(fi)
    book=dict(trial=i,produced=len(first),production_calls=2*len(first),n_truth=int(raw['truth'].sum()),
              n_first=int(first.sum()),n_both=int(both.sum()),scale_first_attempts=cal,
              scale_both_attempts=2*cal,selected_analysis_calls=32000,selected_scale_first=2000,
              priority_single_both_attempts=2*n0,priority_single_first_attempts=n1,
              priority_pair_attempts=2*m0,raw_order_sha=w.sig(raw['uid'][order]),
              eligible_added=int(first.sum()-both.sum()),release_set_changes=len(np.setdiff1d(of,ob)),
              release_train_changes=len(np.setdiff1d(of[:8000],ob[:8000])),
              priority_set_changes=len(np.setdiff1d(inew,io)),priority_train_changes=len(np.setdiff1d(inew[:8000],io[:8000])))
    return rows,sides,[book],fail
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shards',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();os.environ['LS_RAW']=str(args.shards.resolve())
    assert args.shards.is_dir()
    args.out.mkdir(exist_ok=True,parents=True)
    allrows=[[],[],[],[]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,out in enumerate(ex.map(compute,range(100,102 if args.smoke else 132)),1):
            for group,rr in zip(allrows,out):group.extend(rr)
            print(i,'blocks checked',flush=True)
    for name,rs in zip(['intervals','sides','accounting','failures'],allrows):
        cols=list(dict.fromkeys(k for r in rs for k in r))
        with (args.out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
            cw=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');cw.writeheader();cw.writerows(rs)
if __name__=='__main__':main()
