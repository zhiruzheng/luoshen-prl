from common import *
import pandas as pd
from math import ceil
def timing():
 t=data('v10_selective_resimulation')['cb_timing_benchmark']
 H=t['hard_scatter_g4_sec_stageB_mean'];G=t['pythia8_gen_ms_per_event']/1000
 rows=[]
 for mu in (40,140,200):
  B=t['by_mu'][str(mu)]['cb_ms_mean']/1000
  for method in ('single','full','pu12','puEqDet','puEqTot'):
   n={'single':24000,'full':12000,'pu12':12000,'puEqDet':int(12000*(2*H+2*B)/(H+2*B)),'puEqTot':int(12000*(2*H+2*B+G)/(H+2*B+G))}[method]
   for basis in ['all_accepted','raw_at_observed_nominal_yield']:
    factor=1 if basis=='all_accepted' else 32000/26497
    events=ceil(n*factor);p=ceil(2000*factor)
    g4=events*(2 if method=='full' else 1);ov=events*(1 if method=='single' else 2)
    d=(H*g4+B*ov)/3600;cost=d+G*events/3600
    pilot=p*(G+2*H+4*B)/3600
    rows.append(dict(mu=mu,basis=basis,strategy=method,selected=n,raw=events,hard=g4,views=ov,det_h=d,inc_gen_h=cost,
      fresh_pilot_raw=p,pilot_h=pilot,pilot_plus_new_h=cost+pilot,pilot_plus_new_hard=g4+2*p))
 write(EV/'cost.csv',rows)
def splits():
 rows=[]
 for det in ('pf','calo'):
  for mu in (40,140,200):
   for i in range(100):
    for table in (19,22):
     seed=(220000+173*i if table==19 else 660000+211*i)+1000*mu+500*(det=='calo')
     rng=np.random.default_rng(seed);idx=rng.permutation(26497-2000)[:24000]+2000
     row=dict(table=table,det=det,mu=mu,trial=i,seed=seed,nom24=uid_hash(idx),nom12=uid_hash(idx[:12000]))
     if table==19:
      r1=rng.choice(8329,6000,False);r3=rng.choice(8081,6000,False)
      a=rng.choice(8329,5100,False);b=rng.choice(4015,900,False)
      mix=np.r_[a,b+100000][rng.permutation(6000)]
      row.update(r1=uid_hash(r1),r3=uid_hash(r3),alt=uid_hash(mix))
     else:
      p=rng.permutation(8329);ref=p[:3329];r1=p[3329:]
      assert not np.intersect1d(ref,r1).size
      tr,ce=rng.binomial(1250,.15),rng.binomial(3750,.15)
      w=rng.permutation(4015)+100000
      mix=np.r_[np.r_[r1[:1250-tr],w[:tr]][rng.permutation(1250)],np.r_[r1[1250-tr:5000-tr-ce],w[tr:tr+ce]][rng.permutation(3750)]]
      assert len(np.unique(mix))==5000 and not np.intersect1d(ref,mix).size
      row.update(r1=uid_hash(r1),ref=uid_hash(ref),alt=uid_hash(mix),W_fit=tr,W_eval=ce)
     rows.append(row)
 write(EV/'G4_splits.csv',rows)
def s22():
 keys=['det','mu','obs','reg','trial','method']
 files=[SRC/'results/independent_qcd_ref/trials.csv',BASE/'replay22/trials.csv']
 a,b=[pd.read_csv(f,float_precision='round_trip').set_index(keys,verify_integrity=True).sort_index() for f in files]
 assert a.index.equals(b.index) and len(a)==60000
 assert np.isfinite(b.values).all()
 diff=(a-b).abs()
 rep=dict(archive=sha(files[0]),replay=sha(files[1]),rows=len(b),changed=(diff>0).sum().to_dict(),max_abs=diff.max().to_dict())
 assert (b.lo_2s<=b.hi_2s).all()
 assert ((b.lo_2s<=b.true_delta)&(b.true_delta<=b.hi_2s)).eq(b.cov_2s).all()
 assert (b.margin_1s>0).eq(b.excl_1s).all()
 assert ((b.lo_2s>0)|(b.hi_2s<0)).eq(b.excl_2s).all()
 print(rep)
 js(EV/'S22_comparison.json',rep)
 b.groupby(level=[0,1,2,3,5]).agg(dict(cov_2s='sum',excl_1s='sum',excl_2s='sum',width_2s='mean',margin_1s='mean')).to_csv(EV/'S22_cells.csv')
def s19():
 old=data('v10_selective_resimulation')['block3_phase3_4_100tr_budget']
 new=json.loads((EV/'S19.json').read_bytes())
 rows=[]
 for name,x in new.items():
  for obs,r in x['by_obs'].items():
   for reg,d in r.items():
    for meth,t in d.items():
     u=old[name]['by_obs'][obs][reg][meth]
     z=dict(dataset=name,observable=obs,regime=reg,method=meth)
     for k in ['w_mean','w_sd','cov','excl_1s','excl_2s','eta_cert_vs_k1_pct']:
      if k in t:z[k]=t[k];z['diff_'+k]=t[k]-u[k]
     rows.append(z)
 df=pd.DataFrame(rows);assert len(df)==1056
 print(df.filter(regex='^diff').abs().max())
 print(df[(df.dataset=='pf_mu200')&(df.regime=='r1')&(df.method=='pu_12k')][['observable','w_mean','eta_cert_vs_k1_pct']])
 df.to_csv(EV/'S19_comparison.csv',index=False)
 long=[]
 for path in sorted((BASE/'S19').glob('*.json')):
  ch=json.loads(path.read_bytes())
  for obs,regs in ch['rec'].items():
   for reg,methods in regs.items():
    for method,slot in methods.items():
     for j,w in enumerate(slot['w']):
      long.append(dict(det=ch['det'],mu=ch['mu'],trial=ch['t_start']+j,obs=obs,reg=reg,method=method,width=w))
 raw=pd.DataFrame(long)
 assert len(raw)==105600 and not raw.duplicated(['det','mu','trial','obs','reg','method']).any()
 raw.to_csv(EV/'S19_widths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
 if '19' in sys.argv:s19()
 else:timing();splits();s22()
