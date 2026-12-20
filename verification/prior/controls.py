"""Run-2 generator stress tests. The reference is kept fixed within each table."""
from coverage_replay import *
import inspect
import run_inpac_step1_autopsy_and_obs_k2 as o
def init():
 global n,b,h,qref,sref
 n,obs=inp();b,h=obs[0],obs[3]
 x,y,z=n['X'],n['Y1'],n['Y2']
 s=y.std(0,ddof=1)
 v._G.update(X_nom=x,Y1_nom=y,Y2_nom=z,sd_y=s,B_sm6=.376,B_sm_7d={'W_2D_mSD_smooth':.185})
 o._G.update(X_all=x,Y1_all=y,Y2_all=z,sd_y=s)
 qref=score(np.vstack([x,b['X']]),7)
 sref=score(b['X'],10)
 src=inspect.getsource(v._run_excl_trial)
 src=src.replace('Yq = Y_pool[rng.permutation(len(Y_pool))[:N_OBS]]','pick = rng.permutation(len(Y_pool))[:N_OBS]\n        if not obs_name.startswith("R4"):continue\n        Yq = Y_pool[pick]')
 src=src.replace('for fname in ("W_1D_step", "W_2D_smooth", "W_2D_mSD_smooth", "mean_mSD", "mean_mass"):','for fname in ("W_2D_mSD_smooth",):')
 assert 'pick =' in src
 exec(src,v.__dict__)
def score(x,i):
 return float(np.mean(v.eval_excl_funcs(x)['W_2D_mSD_smooth'] if i==7 else o.eval_obs(x,'W_2D_smooth')[0]))
def merged(d):
 a=d['genaxis'];m=d['meta']
 ok=np.isfinite(m[:,[11,12,15,16]]).all(1)
 def dr(j):return np.hypot(m[:,j]-a[:,0],(m[:,j+1]-a[:,1]+np.pi)%(2*np.pi)-np.pi)
 return ok,(dr(11)<.8)&(dr(15)<.8)&ok
def simulate(case,table,scale=1.,ntag=20):
 w=case.split('_')[0]
 d=h if w=='archive' else pool(w)
 if 'common' in case:
  z=d['meta'];mask=(z[:,1]>=210)&(abs(z[:,5]-91)<=25)
  d={k:a[mask] for k,a in d.items()}
 assert len(d['X'])>=2400
 d['uid']=np.arange(len(d['X']))+100000
 if 'meta' in d:d['valid'],d['merged']=merged(d)
 if table==7:
  y=mix(b,d);ref=qref
  v._G['Y_obs_pools']=dict(zip(rnames(),[b['Y'],None,np.empty((15999,0)),y['Y']]))
  tr0=55000
 else:
  g=np.random.default_rng(777)
  ir=g.choice(len(b['Y']),10200,False);iw=g.choice(len(d['Y']),1800,False)
  y={k:np.concatenate([b[k][ir],d[k][iw]]) for k in ['X','Y','uid']}
  ref=sref;o._G['Y_r4']=y['Y']
 y['Y'][:,3]*=scale
 index=y['uid'][y['uid']>=100000]-100000
 r4=score(y['X'],table)
 nt=len(index);miss=0
 if 'meta' in d:
  merge=int(d['merged'][index].sum()) if w!='hard' else 0
  miss=int((~d['valid'][index]).sum()) if w!='hard' else 0
 else:merge=None;miss=None
 rows=[]
 for tr in range(ntag):
  if table==7:
   job,t=capture(v._run_excl_trial,tr)
   u=job['regimes'][rnames()[3]]['W_2D_mSD_smooth'];lo=u['B6_lo95_2s'];hi=u['B6_hi95_2s']
   select=t['pick'];mc=t['p_nom'][:16000]
  else:
   job,t=capture(o._run_obs_trial,('W_2D_smooth',tr,.376))
   lo=job['lo_k2'];hi=job['hi_k2']
   select=np.arange(12000);mc=t['p_nom'][:16000]
  sl=y['uid'][select];wi=sl[sl>=100000]-100000
  rows.append(dict(table=table,case=case,sd_scale=scale,trial=tr,n_pool=len(d['X']),ref=ref,truth=r4,delta=r4-ref,
    n_replace=nt,n_merged=merge,merged_fraction=merge/nt if merge is not None else None,missing_qq=miss,
    sample_replaced=len(wi),sample_merged=int(d['merged'][wi].sum()) if merge is not None and w!='hard' else None,
    lower=lo,upper=hi,width=hi-lo,margin=lo-ref,excluded=int(lo>ref or hi<ref),lower_above=int(lo>ref),mc=uid_hash(mc),target=uid_hash(sl)))
 return rows
def run(cases):
 init()
 for case in cases:
  for sc in ([1.,.975,1.025] if case=='archive' else [1.]):
   for i in [7,10]:
    start=time.time();r=simulate(case,i,sc)
    folder=HIST if case=='archive' and sc==1 else ALT if sc!=1 or 'common' in case else OUT
    write(folder/f'S{i}_{case}_{sc}.csv',r)
    print(case,i,sc,round(time.time()-start,1),r[0]['merged_fraction'],r[0]['delta'],np.mean([q['width'] for q in r]),np.mean([q['margin'] for q in r]),sum(q['excluded'] for q in r),flush=True)
if __name__=='__main__':run(sys.argv[1:])
