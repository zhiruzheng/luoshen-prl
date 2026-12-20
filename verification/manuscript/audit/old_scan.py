"""Use the surviving older V6 interval rows as a positive control for the archive search."""
from lab import *
select_version('historical')
from run_inpac_step1_autopsy_and_obs_k2 import eval_obs
dst=out/'01'
def run():
 a,b=inputs()
 def truth(i,h):
  z,sc,_=eval_obs(b[i]['X'],h)
  return float(np.mean(z)*sc)
 trials=[]
 for path in sorted((old/'results_real_cpp_k2'/'v6_shards').glob('shard_*.json')):
  for f,t,o in load(path)['b2c']:
   for h,d in o.items():
    ref=truth(0,h);target=(1-f)*ref+f*truth(3,h)
    for k in ['k1','k2','fl']:
     l,u=d['lo_'+k],d['hi_'+k]
     assert np.isfinite([l,u,target]).all() and l<=u and abs((u-l)-d['w_'+k])<1e-10
     trials.append(dict(file=path.name,sig_fraction=f,trial=t,seed=410000+137*t+round(f*1000),B=.376,query=h,method=k,lo=l,hi=u,truth=target,ref=ref,hit=int(l<=target<=u),excl=int(not l<=ref<=u)))
 assert len(trials)==len({(r['sig_fraction'],r['trial'],r['query'],r['method']) for r in trials})==1800
 for k in ['k1','k2','fl']:
  for f in [0,.15]:
   g=[x for x in trials if x['method']==k and x['query']=='mean_mass' and x['sig_fraction']==f]
   print(k,f,len(g),sum(x['hit'] for x in g),np.mean([x['hi']-x['lo'] for x in g]))
 table(dst/'v6_distinct_scan.csv',trials)
if __name__=='__main__':run()
