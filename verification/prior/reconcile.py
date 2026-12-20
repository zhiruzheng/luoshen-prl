from common import *
import pandas as pd
sys.path.insert(0,str(FIX/'src'))
from coverage_ledger import count_hits
keys=rnames()
def get(path):
 a=pd.read_csv(path,float_precision='round_trip');a['file']=path.name;return a
def summarize(d):
 r=[]
 for (case,m),g in d.groupby(['case','method']):
  assert g.truth.nunique()==1
  hits=count_hits(g.to_dict('records'))
  r.append(dict(case=case,method=m,file=g.file.iloc[0],n=len(g),truth=g.truth.iloc[0],width=g.width.mean(),hits=hits))
 return r
def paired(d,name):
 r=[]
 for k,g in d.groupby('case'):
  a,b=[g[g.method==m].sort_values('trial') for m in ['k1','k2']]
  assert np.array_equal(a.mc_order.values,b.mc_order.values) and np.array_equal(a.target_order.values,b.target_order.values)
  diff=a.width.to_numpy()-b.width.to_numpy()
  r.append(dict(protocol=name,case=k,w1=a.width.mean(),w2=b.width.mean(),gain_pct=100*(1-b.width.mean()/a.width.mean()),wins=int((diff>0).sum()),se=diff.std(ddof=1)/np.sqrt(len(diff)),hits1=count_hits(a.to_dict('records')),hits2=count_hits(b.to_dict('records'))))
 return r
def audit():
 ext=get(HIST/'S56_external_server.csv')
 v3=get(HIST/'S56_paired_server.csv')
 matched=get(ALT/'S56_matched_server.csv')
 seeds=get(ALT/'S56_seed_check_server.csv')
 actual=pd.concat([seeds,v3[v3.case==keys[-1]]])
 s5=data('v3_final_audit')['paired_width_20tr']
 s5[keys[-1]]=data('final_closures')['closure_A_r5_20tr_nonasymp_bet']
 s6=data('strict_lb_and_external_baselines')['pillar2_fair_external_baselines_20tr']
 p=data('p0_p1_closure')['regimes']
 r=[]
 for tab,frame in [('S5',actual),('S6',pd.concat([actual[actual.method=='k2'],ext]))]:
  for rec in summarize(frame):
   c,m=rec['case'],rec['method']
   if tab=='S5':
    width=s5[c]['mean_'+m+'_GeV']
    stored=s5[c].get('cov_'+m+'_of_20')
    origin='FC computed' if stored!=None else 'width only'
    if c!=keys[-1] and m=='k2':
     origin='P0/P1 separate aggregate fraction x 20'
     stored=p[c]['cert_20tr']['cov_k2_meanM']*20
   else:
    key={'k2':'Luoshen','flci_split':'FLCI_32kx1_split','flci_nosplit':'FLCI_32kx1_nosplit','obu_coarse':'OBU_Coarse1D_32kx1'}[m]
    width=s6[c][key+('_16kx2_nonasymp_GeV' if m=='k2' else '_GeV')]
    stored=s6[c][key+'_cov_of_20'];origin='literal (invalid evidence)' if m=='k2' else 'computed aggregate'
   r.append(dict(table=tab,**rec,original_trial_endpoints='unavailable',stored_count=stored,count_source=origin,archived_width=width,width_difference=rec['width']-width))
 write(HIST/'S56_check.csv',r)
 a=paired(actual,'reconstructed');b=paired(v3,'server_as_found')
 for x in a:
  w=s5[x['case']]
  x.update(delta_se=x['se']-w['diff_se_GeV'],delta_wins=x['wins']-w['wins_of_20'])
 a+=b+paired(get(OUT/'S56_regen.csv'),'regenerated')+paired(pd.concat([get(ALT/'S56_paired_release.csv'),get(ALT/'S56_public_crn_release.csv')]),'release_code')
 write(ALT/'S5_comparison.csv',a)
 print(pd.DataFrame(a).round(6).to_string(index=False))
 print('maximum |width drift|',max(abs(row['width_difference']) for row in r),'min hits',min(row['hits'] for row in r))
 # Match observation row order, simulation permutation and reference across the arms.
 d=pd.concat([v3,matched]);d['truth']=d.alt_obs_only
 for _,g in d.groupby(['case','trial']):
  assert len(g)==5 and all(g[k].nunique()==1 for k in ['mc_order','target_order','truth','B','eps1','eps2','alpha_pw'])
 write(ALT/'S6_matched.csv',summarize(d))
 print(d.pivot_table(index='case',columns='method',values='width').round(4))
if __name__=='__main__':audit()
