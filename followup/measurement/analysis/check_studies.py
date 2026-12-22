"""Run in an unpacked copy. Recheck published comparisons without the private event arrays."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
p=Path(__file__).resolve().parents[1]/'records/studies'
def read(k):return pd.read_csv(p/(k+'.csv'),keep_default_na=False)
def test():
 assert __debug__
 for name,n in [('scan',768),('zoom',768),('grid',27648)]:
  d=read(name+'/trials')
  assert len(d)==n and (d.up==(d.lo>d.refhi)).all() and (d.down==(d.hi<d.reflo)).all() and not d.down.any()
  assert np.allclose((d.lo+d.hi)/2-d.truth,d.bias,rtol=0,atol=1e-12)
  assert np.allclose(d.margin,d.lo-d.refhi,rtol=0,atol=1e-12)
  assert np.allclose(d.hi-d.lo,d.width,rtol=0,atol=1e-12)
  assert (d.groupby(['hyp','trial','per_mille','m0','sigma','tau','transition'])[['truth','train','eval','labels']].nunique()==1).all().all()
  if name=='scan':
   main=d[d.hyp!='nested0']
   a=main[main.per_mille==150]
   assert a.n_merged.sum()==37441*3
   assert list(a.groupby('method').up.sum())==[17,31,16]
   t=a.pivot(index='trial',columns='method',values='up')
   assert ((t.k2-t.k1)>0).sum()==14 and ((t.k2-t.k1)<0).sum()==0
   assert binomtest(14,14).pvalue==.0001220703125
   assert not main[main.per_mille==0].up.any()
   assert np.allclose(100*np.sqrt((a.bias**2).groupby(a.method).mean()),[1.670211,1.329756,1.785902],atol=.0001)
  if name=='grid':
   assert d[d.hyp=='null'].up.sum()==0
   a=d[d.hyp=='inject'].copy()
   a['squared']=a.bias**2
   g=a.groupby(['m0','sigma','tau','transition','method'])
   r=g.squared.mean().unstack()
   assert (r.k2<r.k1).sum()==(r.k2<r.split_flci).sum()==144
   u=g.up.sum().unstack()
   assert [(u.k2>u.k1).sum(),(u.k2==u.k1).sum(),(u.k2<u.k1).sum()]==[77,45,22]
   assert list(u.loc[80.4,14,.55,.08])==[26,32,27]
   w=g.width.mean().unstack()
   assert (w.k2>w.k1)[u.k2<u.k1].all()
 a=read('pileup/trials')
 assert len(a)==18000 and not a.empty and not a.duplicated(['mu','per_mille','trial','method','obs']).any()
 assert ((a.lo_2s>0)|(a.hi_2s<0)).equals(a.excl_2s.astype(bool))
 assert np.allclose(a.hi_2s-a.lo_2s,a.width_2s)
 z=a[(a.obs=='mean_mSD')&(a.mu==200)&(a.per_mille==200)]
 assert list((z.lo_2s>0).groupby(z.method).sum().loc[['k1_24k','pu_12k','pu_eqcpu','full_12k']])==[1,78,83,89]
 for which,sz,res in [('radius_trials',81,[0,0,8,8,4,5]),('radius_secondary',2304,[0,0,204,250,37,224])]:
  t=read(which)
  assert len(t)==sz and (t.up==(t.lo>t.refhi)).all()
  if 'hyp' in t:t=t[t.hyp=='injected']
  assert list(t[t.method!='split_flci'].groupby(['radius','method']).up.sum())==res
 dep=read('depth/fixed_bridge')
 assert (dep.hard*dep.k==24000).all() and np.allclose(dep.tangent+dep.stat+dep.clipping,dep.width)
 assert dep.loc[dep[dep.target=='mass'].width.idxmin(),'k']==2
 t=read('tables/migration_grid');t=t[t.benchmark==1]
 for z in ['pilot','test']:
  chosen=t.loc[t.groupby('mu')[z].idxmin()]
  assert list(chosen.showers)==[1]*3 and list(chosen.overlays_per_shower)==[9,6,6]
 print('Verified all five studies from numerical records.')
if __name__=='__main__':test()

def audit_followup():
 z=read('controls/matched_trials')
 assert len(z)==96 and z.attempts.eq(32000).all()
 assert np.allclose(z.hi-z.lo,z.width) and np.allclose(z.conditional_term+z.stat,z.width)
 w=z.pivot(index='block',columns='arm',values='width')
 assert len(w)==32 and (w.single>w.paired).all()
 assert list(w.index)==list(range(100,132)) and z.groupby('block').truth.nunique().eq(1).all()
 np.testing.assert_allclose(w.loc[100,['single','shared','paired']],[7.9150757,10.96892714,6.97384272],atol=1e-7)
 a=read('controls/matched_summary')
 ix=np.random.default_rng(272120).integers(0,32,(20000,32))
 for _,row in a.iterrows():
  d=(w[row['first']]-w[row['second']]).to_numpy()
  np.testing.assert_allclose([d.mean(),*np.percentile(d[ix].mean(1),[2.5,97.5])],[row.mean_change,row.ci_lo,row.ci_hi],atol=1e-9)
  assert sum(d>0)==row.positive
 m=read('controls/merged_masses').set_index('name')
 assert m.n.eq(37441).all()
 np.testing.assert_allclose(m.loc[['truth_softdrop','reco_softdrop'],'median'],[82.15,78.12],atol=.005)
 rr=read('radius_secondary')
 r=read('controls/radius_check')
 for _,row in r.iterrows():
  g=rr[rr.radius==row.R];u=g.groupby(['split','method']).up.sum().unstack()
  assert [sum(u.k2>u.k1),sum(u.k2==u.k1),sum(u.k2<u.k1)]==[row.up_more,row.up_equal,row.up_less]
 print('Matched controls and radius permutations verified.')
if __name__=='__main__':audit_followup()
