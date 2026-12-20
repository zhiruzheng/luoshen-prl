"""Replay exact fixed/refresh folds, keep row IDs private. The released code is not overwritten."""
from __future__ import annotations
from common import *
import argparse,ast,time
import run_inpac_v6_profli_closures as v6
import inpac_certifier_core as core
import run_inpac_p0_p1_closure as p0
S=BASE/'server';d=S/'prod_data'
R='R4_BoostedW_15pct'
def fdef(p,n):return next(a for a in ast.parse(p.read_text(encoding='utf-8-sig')).body if isinstance(a,ast.FunctionDef) and a.name==n)
def eq(module,func):
 a=fdef(S/Path(module.__file__).name,func);b=fdef(Path(module.__file__),func)
 return ast.dump(a)==ast.dump(b)
def archival():
 m=ast.Module(body=[fdef(S/Path(v6.__file__).name,'_sample_obs_reg')],type_ignores=[])
 g={'np':np,'N_OBS':12000,'_G':v6._G}
 exec(compile(m,'INPAC_sampler','exec'),g)
 return g['_sample_obs_reg']
def run(mode,start,end):
 assert eq(core,'paired_mm_kl_weights_6d') and eq(p0,'single_mm_kl_weights_6d') and eq(v6,'_job_block1')
 n=np.load(d/'nom_monash_k2.npz');X,Y,Z=n['X'],n['Y1'],n['Y2']
 a=np.load(d/'obs_closure_monash.npz');b=np.load(d/'obs_zw_signal.npz')
 t=.85*v6.eval_H(a['X']).mean(0)+.15*v6.eval_H(b['X']).mean(0)
 ds={'R1_Closure':{'Y':a['Y']},'ZW_sig':{'Y':b['Y']}}
 v6._G.update(obs=ds)
 literal=archival();rows=[];unit=[]
 raw={}
 for p in sorted((S/'results_real_cpp_k2/v6_shards').glob('*.json')):
  for k,tr,r in json.loads(p.read_bytes())['b1']:
   if k.startswith(R):
    assert (k,tr) not in raw
    raw[k,tr]=(r,p.name)
 assert len(raw)==200
 st=time.perf_counter();target=HIST if mode in ('refresh','fixed','units') else ALT
 ids=BASE/'splits'/mode;ids.mkdir(exist_ok=True,parents=True)
 for which in (['refresh','fixed'] if mode=='units' else [mode]):
  fix=which!='refresh';key=R+('_fixedTarget' if fix else '')
  for tr in range(start,end):
   seed=(250000 if fix else 150000)+313*tr+sum(map(ord,R))%991
   g=np.random.default_rng(seed);perm=g.permutation(len(X))[:32000]
   idsQ=np.random.default_rng(12495) if fix else g
   iq=idsQ.choice(len(a['Y']),10200,False);iw=idsQ.choice(len(b['Y']),1800,False)
   ix=np.r_[iq,100000+iw]
   if which in ('shuffle','refresh'):ix=ix[idsQ.permutation(len(ix))]
   if which=='wfirst':ix=np.r_[100000+iw,iq]
   o=np.vstack([a['Y'][iq],b['Y'][iw]])
   obs=np.empty_like(o);obs[ix<100000]=a['Y'][ix[ix<100000]];obs[ix>=100000]=b['Y'][ix[ix>=100000]-100000]
   if which!='wfirst':
    h=np.random.default_rng(seed);h.permutation(len(X))
    check=(v6._sample_obs_reg if which=='shuffle' else literal)(R,h,fixed_target=fix)
    assert np.array_equal(check,obs)
   if mode!='units':np.savez_compressed(ids/f'{tr:03d}.npz',sim=perm,obs=ix)
   orig,shard=raw[key,tr]
   for k,lab in [(1,'SingleMM_KL_k1'),(2,'PairedMM_KL_k2')]:
    ii=perm[:32000//k];H=v6.eval_H(X[ii]);origfit=orig[lab]
    if mode=='units':w=np.ones(len(ii));hp={}
    elif k==1:w,hp=v6.single_mm_kl_weights_6d(X[ii],Y[ii],obs)
    else:w,hp=v6.paired_mm_kl_weights_6d(X[ii],Y[ii],Z[ii],obs)
    est=(w/w.sum())@H
    W=v6.w1_binned(est[:10],t[:10],v6.BIN_EDGES)
    pars=hp.get('hp',hp.get('ls'))
    row=dict(case=which,trial=tr,k=k,seed=seed,shard=shard,n_sim_fit=int(.75*len(ii)),n_sim_val=int(.25*len(ii)),
     fit_bg=sum(ix[:9000]<100000),fit_w=sum(ix[:9000]>=100000),val_bg=sum(ix[9000:]<100000),val_w=sum(ix[9000:]>=100000),
     obs_sha=uid_hash(ix),mc_sha=uid_hash(ii),hp=str(pars),fallback=int(pars is None) if mode!='units' else '',unit=int(np.ptp(w)==0),
     ESS=hp.get('ess_frac',1.),W1=W,archive=origfit['W1'],diff=W-origfit['W1'],mean=est[11],orig_mean=origfit['mean_mass'],
     win=est[10],orig_win=origfit['W_win'],soft=est[12],orig_soft=origfit['W_2D_mSD'])
    rows.append(row)
   if (tr+1)%5==0:
    write(target/f'v6_{mode}_{start:03d}.csv',rows)
    if (tr+1)%20==0:print(which,tr+1,round(time.perf_counter()-st,2),flush=True)
 write(target/f'v6_{mode}_{start:03d}.csv',rows)
 for k in (1,2):
  r=[x for x in rows if x['k']==k]
  print(mode,k,len(r),np.mean([x['W1'] for x in r]),np.max([abs(x['diff']) for x in r]),sum(x['unit'] for x in r))
if __name__=='__main__':
 mode=sys.argv[1];a,b=map(int,sys.argv[2:])
 if mode in ['refresh','shuffle'] and (a,b)==(0,100):
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(3) as ex:
   jobs=[ex.submit(run,mode,l,h) for l,h in [(0,34),(34,67),(67,100)]]
   for j in jobs:j.result()
  out=HIST if mode=='refresh' else ALT
  results=[]
  for i in (0,34,67):
   with open(out/f'v6_{mode}_{i:03d}.csv') as f:results+=list(csv.DictReader(f))
  assert len(results)==len(set((x['trial'],x['k']) for x in results))==200
  write(out/f'v6_{mode}_all.csv',results)
 else:run(mode,a,b)
