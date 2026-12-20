"""Independent audit of the three central numerical statements with archived inputs."""
from common import *
import time
def witness():
 sys.path.insert(0,str(BASE/'server'))
 import inspect,run_inpac_p0_p1_p2_ult_audit as w
 from threadpoolctl import threadpool_limits
 src=inspect.getsource(w.run_block1_witness_audit)
 # Stop immediately after calibration and the two classifiers. No MMD permutation matrix or OF training.
 a=src.index('    for B_targ');i=src.index('\n\n',src.index('            flush=True,',src.index('SplitA-EB99 gap=',a)))
 src=src[:i]+'\n    return out_b1\n'
 src=src.replace('twosamp_wb = perm_mmd_and_energy_test(Qp_full, Qm_full, n_sub=3000, n_perm=500, seed=2026)','twosamp_wb = {}')
 assert 'perm_mmd_and_energy_test(' not in src
 w.BASE=BASE/'server'
 if 'extended' in sys.argv:
  # The original MLP reached its 60-epoch cap. Keep its architecture and seed.
  fn=inspect.getsource(w.eval_clf_pair).replace('max_iter=60,','max_iter=300,')
  fn=fn.replace('"mlp_auc": auc_mlp','"mlp_auc": auc_mlp,"epochs":mlp.n_iter_')
  exec(fn,w.__dict__)
  src=src.replace('            twosamp_wb = {}','''            twosamp_wb = {}
            out_b1["splitA_boot99_auc"] = eval_clf_pair(Qp_c_tr,Qm_c_tr,Qp_c_va,Qm_c_va,seed=42)
            Q1,Q2 = _samp(ia,ev_cert["_wp1"],6000),_samp(ia,ev_cert["_wm1"],6000)
            Q3,Q4 = _samp(ib,ev_cert["_wp1"],6000),_samp(ib,ev_cert["_wm1"],6000)
            out_b1["splitA_EB_auc"] = eval_clf_pair(Q1,Q2,Q3,Q4,seed=42)
            ''')
 exec(src,w.__dict__)
 with threadpool_limits(limits=1):d=w.run_block1_witness_audit()
 js(ALT/'witness_extended.json' if 'extended' in sys.argv else EV/'witness.json',d)
 print(d['witness_B_0465_two_sample_tests'])
def anova():
 import inspect
 os.environ['LUOSHEN_G4_RUN_ROOT']=str(BASE)
 import run_inpac_v10_selective_pu as m
 import run_inpac_v9_geant4_closure as v
 from scipy.stats import spearmanr
 m._load_globals()
 src=inspect.getsource(v.run_part2_anova_and_pilot)
 # Recompute pilot moments and full decomposition. Do not use bootstrap error bars here.
 src=src.replace('n_boot=1000','n_boot=10')
 exec(src,v.__dict__)
 p=v.run_part2_anova_and_pilot(m._G['nom'],m._G['r3'])
 js(EV/'pilot_replay.json',p)
 with open(HIST/'archived_rank.csv') as f:r=list(csv.DictReader(f))
 vals=p['pilot_rho_py8']
 for d in r:
  d['pilot_now']=vals[d['cell']]['rho']
  d['delta']=d['pilot_now']-float(d['rho'])
 write(EV/'rank_replay.csv',r)
 print('pilot maximum change',max(abs(d['delta']) for d in r))
 for k in ['r1','r3','r4']:print(k,spearmanr([d['pilot_now'] for d in r],[float(d[k]) for d in r])[0])
 print(str(p['full_anova_py8']['pf_mu200_mean_mSD'])[:390])
if __name__=='__main__':(witness if 'witness' in sys.argv else anova)()
