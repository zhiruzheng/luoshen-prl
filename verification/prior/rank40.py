from common import *
import concurrent.futures,inspect
import run_inpac_v9_geant4_closure as v
from luoshen_checks import load_cache
def init():
 s=inspect.getsource(v._run_blind_trial)
 exec(s[:s.index('    # R2 (A14)')]+'    return tr,jn,mu,trial_out\n',v.__dict__)
 for k,name in zip(['nom','r1','r2','r3','zw'],['py8_nom_32k','py8_r1_10k','py8_a14_5k','hw7_pair_10k','py8_zw_5k']):
  v._G[k]=load_cache(BASE/'merged_npz'/('g4_'+name+'.npz'),k in ('nom','r3'))
 v._G['n_pilot']=2000
def task(job):
 tr,det,mu,out=v._run_blind_trial(job)
 return [dict(cell=f'{det}_mu{mu}_{obs}',trial=tr,reg=reg,**d) for reg in ['r1','r3','r4'] for obs,d in out[reg].items()]
if __name__=='__main__':
 import pandas as pd
 from scipy.stats import spearmanr
 jobs=[(i,d,d[0],mu) for d in ['pf','calo'] for mu in [0,40,140,200] for i in range(20)]
 with concurrent.futures.ProcessPoolExecutor(5,initializer=init) as e:
  rows=[]
  for b in e.map(task,jobs):
   rows.extend(b)
   if len(rows)%300==0:print(len(rows),flush=True)
 assert len(rows)==2400
 write(EV/'rank40_trials.csv',rows)
 trials=pd.DataFrame(rows)
 q=pd.read_csv(EV/'rank_replay.csv').set_index('cell')
 for reg in ['r1','r3','r4']:
  mean=trials.loc[trials.reg==reg].groupby('cell')[['k1_w','k2_w']].mean()
  q[reg+'_replay']=100*(1-mean.k2_w/mean.k1_w)
  print(reg,spearmanr(q.pilot_now,q[reg+'_replay'])[0],max(abs(q[reg+'_replay']-q[reg])),sum(q[reg+'_replay']>0))
 q.to_csv(EV/'rank40.csv')
