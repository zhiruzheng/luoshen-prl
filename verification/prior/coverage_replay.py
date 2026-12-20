"""Original inputs, in-memory instrumentation at function return. No editing of source or original logs."""
from common import *
import time
S=BASE/'server'
if 'public' not in sys.argv:sys.path.insert(0,str(S))
import run_inpac_v3_final_audit as v
import run_inpac_final_closures as f
import run_inpac_strict_lb_and_external_baselines as e
import inpac_certifier_core as core
def read(n):
 z=np.load(S/'prod_data'/(n+'.npz'))
 return {k:z[k].astype('f8') for k in z.files if k in ('X','Y','Y1','Y2')}
def inp():
 n=read('nom_monash_k2');obs=[]
 for j,s in enumerate(['obs_closure_monash','obs_a14','obs_herwig7','obs_zw_signal','obs_herwig7_jes25']):
  d=read(s);d['uid']=np.arange(len(d['X']))+100000*j;obs.append(d)
 return n,obs
def capture(fn,job):
 got={}
 def callback(frame,event,arg):
  if event=='return' and frame.f_code is fn.__code__:got.update(frame.f_locals)
 sys.setprofile(callback)
 try:out=fn(job)
 finally:sys.setprofile(None)
 return out,got
def replay(kind):
 if kind=='seed_check':
  import inspect
  source=inspect.getsource(v._run_paired_width_trial)
  assert '30000 + 173 * tr' in source
  exec(source.replace('30000 + 173 * tr','10000 + 137 * tr'),v.__dict__)
 n,O=inp();r=rnames();x=n['X'];y=n['Y1'];z=n['Y2']
 if kind=='regen':
  nn=pool('nom');x,y,z=nn['X'],nn['Y'],nn['Y2']
  for j,name in [(0,'r1'),(1,'r2'),(3,'zw210')]:O[j]=pool(name)
 s=np.maximum(y.std(0,ddof=1),1e-6);o=O.copy();o[3]=mix(O[0],O[3]);o.append(O[4])
 if kind=='external':
  o[3]={k:np.concatenate([O[0][k][:13600],O[3][k][:2400]]) for k in ['X','Y','uid']}
 if kind=='matched':assert 'public' not in sys.argv
 B=data('k2_delphes_showdown')['meta']['budgets']
 ep=data('final_closures')['closure_A_nonasymp_crn']['exact_betting_supermartingale']
 ep1,ep2=ep['eps1_P_cert'],ep['eps2_P_cert']
 a={k:float(np.mean(np.clip(t['X'][:,0],0,160))) for k,t in zip(r,o)}
 payload=dict(X_nom=x,Y1_nom=y,Y2_nom=z,sd_y=s,Y_obs_pools={k:t['Y'] for k,t in zip(r,o)},truth_meanM=a)
 v._G.update(payload);e._G.update(payload)
 f._G.update(dict(payload,Y_obs_pool=o[-1]['Y'],X_obs_pool=o[-1]['X']))
 pool0=np.mean(np.clip(np.r_[x[:,0],o[0]['X'][:,0]],0,160))
 label=kind+('_release' if 'public' in sys.argv else '_server')
 file=(ALT if kind in ('matched','seed_check') or 'public' in sys.argv else HIST)/('S56_'+label+'.csv')
 if kind=='regen':file=OUT/'S56_regen.csv'
 if kind=='public_crn':
  f.BASE=S
  cal=f.compute_strict_nonasymp_crn()
  js(ALT/'calibration_release.json',cal)
  scale,blind=f.split_calibration(n,np.load(S/'prod_data/nom_monash_crn_jes25.npz'))
  f._G.update(exception_hi=cal['exception_hi'],X_nom=x[blind],Y1_nom=y[blind],Y2_nom=z[blind],sd_y=scale)
  ep=cal['exact_betting_supermartingale'];ep1,ep2=ep['eps1_P_cert'],ep['eps2_P_cert']
 rows=[];start=time.time()
 for j,k in enumerate(r):
  if kind=='seed_check' and j==5:continue
  if kind=='paired' and 'public' in sys.argv and j==5:continue
  if kind=='regen' and j not in (0,1,3):continue
  if kind=='public_crn' and j!=5:continue
  cfg=dict(B=.376 if j!=3 else .465,eps1=0.,eps2=0.,alpha_pw=.05)
  if j==4:
   cfg.update(eps1=B[k]['eps1'],eps2=B[k]['eps2'])
   if kind=='external':cfg.update(eps1=.0857,eps2=.0911)
  if j==5:cfg.update(eps1=ep1,eps2=ep2,alpha_pw=.04)
  for i in range(20):
   if kind in ('paired','seed_check','regen','public_crn'):
    if j==5:
     w,t=capture(f._run_r5_trial,(i,.376,ep1,ep2,.04))
    else:w,t=capture(v._run_paired_width_trial,(k,i,cfg))
    bounds={'k'+str(h):(float(t['c'+str(h)]['lo']*160),float(t['c'+str(h)]['hi']*160)) for h in (1,2)}
    if kind=='public_crn':bounds={f'k{h}':(t[f'lo{h}'],t[f'hi{h}']) for h in (1,2)}
    for h,(l,u) in bounds.items(): assert abs(u-l-w['w_'+h])<1.e-8
   else:
    w,t=capture(e._run_ext_trial,(k,i,cfg))
    bounds={'flci_split':(t['pt_split']-t['hw_flci_split'],t['pt_split']+t['hw_flci_split']),
            'flci_nosplit':(t['pt_nosplit']-t['hw_flci_nosplit'],t['pt_nosplit']+t['hw_flci_nosplit']),
            'obu_coarse':(t['lo_obu'],t['hi_obu'])}
   for arm,(l,u) in bounds.items():
    truth=pool0 if kind in ('paired','seed_check','regen') and j==0 else a[k]
    hit=int(l<=truth<=u)
    if kind in ('external','matched','public_crn'):assert w['cov_'+arm]==hit
    rows.append(dict(case=k,trial=i,method=arm,lo=l,hi=u,truth=truth,alt_obs_only=a[k],width=u-l,hit=hit,
       obs_only_hit=int(l<=a[k]<=u),seed=(10000+137*i if kind=='seed_check' else 30000+173*i)+sum(map(ord,k))%997,
       mc_order=uid_hash(t['idx32']+(blind.start if kind=='public_crn' else 0)),target_order=uid_hash(o[j]['uid'][t['idxQ']]),**cfg))
   if len(sys.argv)>2 and 'smoke' in sys.argv:return print(rows)
  write(file,rows)
  print(label,k,round(time.time()-start,1),[(arm,sum(q['hit'] for q in rows if q['case']==k and q['method']==arm),np.mean([q['width'] for q in rows if q['case']==k and q['method']==arm])) for arm in bounds],flush=True)
if __name__=='__main__':replay(sys.argv[1])
