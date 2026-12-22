import math,os,sys,hashlib,csv,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from functools import lru_cache
H=Path(__file__).resolve().parents[1]/'records/studies'
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
pars=['m0','sigma','tau','transition']
method=['k1','k2','split_flci']
nom=[76,14,.55,.08]
def load(tag):
 d=pd.read_csv(H/tag/'trials.csv',keep_default_na=False);d['pct']=d.per_mille/10
 assert not d.duplicated(['trial','method','pct','hyp']+pars).any()
 assert (d.down==0).all()
 assert np.allclose((d.lo+d.hi)/2-d.truth,d.bias) and (d.up==(d.lo>d.refhi)).all()
 assert (d.groupby(['trial','pct','hyp']+pars)[['train','eval','truth','reflo','refhi']].nunique()==1).all().all()
 return d
@lru_cache(None)
def binom(k,n):
 c=binomtest(k,n).proportion_ci()
 return 100*c.low,100*c.high
def summary(d,by,n):
 z=[]
 for key,t in d.groupby(by+['method']):
  assert len(t)==n
  l,h=binom(int(t.up.sum()),n)
  z.append(dict(**dict(zip(by+['method'],key)),blocks=n,up=t.up.sum(),down=t.down.sum(),pct_up=t.up.mean()*100,cp_low=l,cp_high=h,truth=100*t.truth.mean(),midpoint=50*(t.lo+t.hi).mean(),bias=100*t.bias.mean(),sd=100*t.bias.std(),rmse=100*np.sqrt((t.bias**2).mean()),margin=t.margin.mean()*100,width=t.width.mean()*100,reference=t.ref.mean()*100,ref_high=t.refhi.mean()*100,merged_mix_pct=t.n_merged.mean()/120,merged_wz_pct=(t.n_merged.sum()/t.per_mille.sum()/12*100 if t.per_mille.sum() else np.nan)))
 return pd.DataFrame(z)
def holm(p):
 ix=np.argsort(p)
 v=np.empty(len(p));v[ix]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[ix]*np.arange(len(p),0,-1)))
 return v
def save(d,name):
 d.to_csv(out/(name+'.csv'),index=False,float_format='%.11g')
def paired(d):
 g=np.random.default_rng(220094);boot=g.integers(0,32,(20000,32));rs=[]
 for (pct,phase),x in d.groupby(['pct','phase']):
  p=x[x.method=='k2'].sort_values('trial')
  for base in ['k1','split_flci']:
   s=x[x.method==base].sort_values('trial')
   assert np.array_equal(s.trial,p.trial)
   diff=p.up.to_numpy()-s.up.to_numpy()
   win=int((diff>0).sum());lose=int((diff<0).sum())
   r=dict(pct=pct,phase=phase,baseline=base,pair_only=win,base_only=lose,mc_p=binomtest(win,win+lose).pvalue if win+lose else 1.)
   for f in ['up','bias','width','margin','rmse','rmse_gain']:
    def effect(ix):
     if f.startswith('rmse'):
      a,b=[np.sqrt(np.mean(x.bias.to_numpy()[ix]**2,axis=-1)) for x in (p,s)]
      return a-b if f=='rmse' else 1-a/b
     return np.mean((p[f].to_numpy()-s[f].to_numpy())[ix],axis=-1)
    r[f]=effect(np.arange(32))*100
    r[f+'_lo'],r[f+'_hi']=np.percentile(effect(boot)*100,[2.5,97.5])
   rs.append(r)
 q=pd.DataFrame(rs)
 for phase in ['main','zoom']:
  ix=(q.phase==phase)&(q.baseline=='k1')&(q.pct>0)
  q.loc[ix,'mc_holm']=holm(q.loc[ix,'mc_p'])
 save(q,'paired_effects')
def delphes():
 d=load('scan');d['phase']=np.where(d.hyp=='nested0','nested0','main')
 e=load('zoom');e['phase']='zoom'
 a=pd.concat([d,e],ignore_index=True);b=summary(a,['pct','phase'],32)
 paired(a);save(b,'fractions')
 r=b[~(b.phase=='nested0')]
 p=[]
 for scope in ['main','with_zoom']:
  for m in method:
   t=r[(r.method==m)&((r.phase=='main')|(scope=='with_zoom'))]
   for v in [50,80,90]:
    u=t[t.pct_up>=v]
    p.append(dict(scope=scope,method=m,criterion=v,first_pct=u.pct.min(),prior_pct=t[t.pct<u.pct.min()].pct.max()))
 save(pd.DataFrame(p),'crossings')
 gr=load('grid')
 anchor=gr[(gr[pars]==nom).all(axis=1)]
 x=anchor.merge(d[(d.hyp=='null')|(d.per_mille==150)],on=['trial','hyp','method'])
 assert len(x)==192
 for k in ['lo','hi','bias','truth','margin','up','reflo','refhi']:
  assert np.allclose(x[k+'_x'],x[k+'_y'],atol=1e-12,rtol=0)
 s=summary(gr,pars+['hyp'],32);save(s,'grid_summary')
 assert s[s.hyp=='null'].up.sum()==0
 q=s[s.hyp=='inject'].pivot(index=pars,columns='method',values=['up','margin','rmse','width','bias','truth'])
 q.columns=['_'.join(pair) for pair in q.columns]
 for f in ['up','margin','bias','width','rmse']:
  q[f+'_delta']=q[f+'_k2']-q[f+'_k1']
 q['rmse_reduction']=100*(1-q.rmse_k2/q.rmse_k1)
 q=q.reset_index()
 assert np.allclose(q.margin_delta,q.bias_delta-.5*q.width_delta)
 save(q,'grid_contrasts')
 only=q[((q[pars]!=nom).sum(axis=1)<=1)]
 save(only,'one_at_a_time')
 print(only[pars+['up_k1','up_k2','up_split_flci','rmse_reduction']].round(2).to_string(index=False))
 print('paired RMSE best',sum((q.rmse_delta<0)&(q.rmse_k2<q.rmse_split_flci)),(q.width_delta<0).sum(),(q.margin_delta>0).sum())
 print('losses, widths higher',(q.loc[q.up_delta<0,'width_delta']>0).sum(),(q.bias_k1<0).sum(),(q.bias_k2<0).sum())
 print(q.rmse_reduction.describe())
 print('grid min max',q.up_delta.min(),q.up_delta.max())
def pu():
 d=pd.read_csv(H/'pileup/trials.csv')
 assert len(d)==18000 and not d.duplicated(['mu','per_mille','trial','obs','method']).any()
 assert (d.groupby(['mu','per_mille','trial','obs'])[['train_w','eval_w','ref_hat']].nunique()==1).all().all()
 assert np.allclose(d.width_2s,d.hi_2s-d.lo_2s)
 u=d.obs=='W_2D_mSD_smooth'
 for f in ['lo_2s','hi_2s','margin_1s','width_2s','true_delta']:d.loc[u,f]*=100
 d['pct']=d.per_mille/10;d['up']=(d.lo_2s>0).astype(int);d['down']=(d.hi_2s<0).astype(int)
 d['mid_err']=(d.hi_2s+d.lo_2s)/2-d.true_delta
 assert (d.up+d.down==d.excl_2s).all()
 s=d.groupby(['mu','pct','obs','method']).agg(splits=('trial','size'),mean_true_delta=('true_delta','mean'),up=('up','sum'),down=('down','sum'),one_sided=('excl_1s','sum'),lower=('lo_2s','mean'),width=('width_2s','mean'),bias=('mid_err','mean'),rmse=('mid_err',lambda v:np.sqrt(np.mean(v**2)))).reset_index()
 assert (s.splits==100).all()
 save(s,'pileup')
 print(s.pivot(index=['mu','obs','pct'],columns=['method'],values='up').to_string())
if __name__=='__main__':
 if sys.argv[1]=='pu':pu()
 else:delphes()
