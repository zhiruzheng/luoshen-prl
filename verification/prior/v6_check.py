from common import *
import pandas as pd
p=[]
for mode in ['fixed','refresh','shuffle','wfirst']:
 folder=HIST if mode in ['fixed','refresh'] else ALT
 path=folder/f"v6_{mode}_{'all' if mode in ['refresh','shuffle'] else '000'}.csv"
 if not path.exists():continue
 d=pd.read_csv(path,keep_default_na=False)
 assert len(d)==(24 if mode=='wfirst' else 200)
 for k,g in d.groupby('k'):
  assert len(g)==len(g.trial.unique())
  assert np.all(g.unit==g.fallback)
  h=dict(mode=mode,k=int(k),n=len(g),W1=g.W1.mean(),sd=g.W1.std(),observed_same_as_archive=int((abs(g['diff'])<1e-5).sum()) if mode in ('fixed','refresh') else None,
         original_W1=g.archive.mean() if mode in ('fixed','refresh') else None,
         max_abs_W1_error=abs(g['diff']).max() if mode in ('fixed','refresh') else None,
         fallback=int(g.fallback.sum()),hp_counts=json.dumps(g.hp.value_counts().to_dict()))
  for col in ['fit_bg','fit_w','val_bg','val_w']:h[col]=float(g[col].mean());h[col+'_range']=str((int(g[col].min()),int(g[col].max())))
  p.append(h)
write(EV/'V6_comparison.csv',p)
print(pd.DataFrame(p)[['mode','k','n','W1','sd','original_W1','max_abs_W1_error','fallback','fit_w','val_w']].round(7).to_string(index=False))
