from coverage_replay import *
def run():
 p=(S/'run_inpac_real_cpp_showdown.py').read_text('utf-8')
 # Execute only the constants, observables and certifier path of the archived trial.
 a=p[p.index('BIN_EDGES ='):p.index('def _run_omnifold_point_only')]
 b=p[p.index('def _run_single_trial'):p.index('    # 1. OmniFold')]
 c=p[p.index('    # 4. Ours Certified Bands'):p.index('    return {\n        "rname": rname')]
 g=dict(vars(core),np=np,time=time)
 exec('from __future__ import annotations\n'+a+b+c.replace('for j in range(13):','for j in range(10):')+'    return bands,idx32,idxQ\n',g)
 n,O=inp();o=mix(O[0],O[3]);k=rnames()[3]
 d=data('k2_delphes_showdown');r=d['regimes'][k]['trials'];t=np.array(r[0]['theta_true']);t1=np.array(d['regimes'][rnames()[0]]['trials'][0]['theta_true'])
 g['_G']=dict(X_nom_all=n['X'],Y1_nom_all=n['Y1'],Y2_nom_all=n['Y2'],sd_y_global=n['Y1'].std(axis=0,ddof=1),Y_obs_pools={k:o['Y']},truth_vecs={k:t})
 rows=[]
 for tr in range(5):
  for rad in [.0979,.08]:
   b,sim,obs=g['_run_single_trial']((k,tr,dict(d['meta']['budgets'][k],B_kl=rad)))
   for method in ['LQM_W2_k2','Archival_k1']:
    lo,hi=[np.array(b[method][z])[:10] for z in ('lo_sim','hi_sim')]
    gap=max(float(np.max(np.abs(v-r[tr][method][z][:10]))) for v,z in [(lo,'lo_sim'),(hi,'hi_sim')])
    rows.append(dict(method=method,trial=tr,radius=rad,mean_width_pp=100*(hi-lo).mean(),max_change_from_archive=gap,hit_R4=int(np.all((lo<=t[:10])&(t[:10]<=hi))),hit_R1=int(np.all((lo<=t1[:10])&(t1[:10]<=hi))),sim=uid_hash(sim),obs=uid_hash(o['uid'][obs])))
   print(tr,rad,rows[-2]['mean_width_pp'],rows[-2]['max_change_from_archive'],flush=True)
   write(ALT/'KL.csv',rows)
if __name__=='__main__':run()
