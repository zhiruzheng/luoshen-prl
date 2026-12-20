from pathlib import Path
import pandas as pd, numpy as np,json
from luoshen_checks import require
def main(root):
    d=pd.read_csv(root/'templates.csv')
    a=pd.read_csv(root/'splits.csv')
    require(len(a)==320 and a[['cal_train','cal_cert','train_cert','target_overlap']].to_numpy().max()==0,'contamination')
    require(len(d)==1280 and (d.empty==False) and d['empty'].sum()==0 and
            len(d.drop_duplicates(['view','mu','obs','k','trial','alpha']))==len(d),'template grid')
    rec=[]
    for (v,mu,o,alpha),df in d.groupby(['view','mu','obs','alpha']):
        z=df.pivot(index='trial',columns='k',values='width')
        require(len(z)==20 and not z.isna().to_numpy().any(),'incomplete')
        dist=z[1]-z[2]
        rec.append(dict(view=v,mu=mu,obs=o,alpha=alpha,single=z[1].mean(),paired=z[2].mean(),wins=(dist>0).sum(),
            gain_pct=100*(1-z[2].mean()/z[1].mean()),gain_min=dist.min(),gain_q10=dist.quantile(.1),
            gain_q90=dist.quantile(.9),gain_max=dist.max(),hit=df['covered'].sum()))
    pd.DataFrame(rec).to_csv(root/'template_summary.csv',index=False)
    b=pd.read_csv(root/'trials.csv')
    c=pd.read_csv(root/'quadratic.csv')
    require(len(b)==2560 and len(c)==320,'broad grid')
    rec=[]
    old=pd.read_csv('baseline/summary.csv')
    for (v,mu,o,k),df in pd.concat([b,c]).groupby(['view','mu','obs','k']):
        z=df.pivot(index='trial',columns='method',values='width')
        require(len(z)==20 and not z.isna().to_numpy().any(),'incomplete')
        dist=z.positive-z.readout
        label='s1_width' if k==1 else 'paired_width'
        oldv=old[(old['view']==v)&(old.mu==mu)&(old.obs==o)&(old['mode']=='prior')][label].item()
        rec.append(dict(view=v,mu=mu,obs=o,k=k,prev_constant=oldv,**z.mean().to_dict(),
               readout_wins=int((dist>1e-8).sum()),readout_losses=int((dist< -1e-8).sum()),
               readout_gain=dist.mean(),gain_q10=dist.quantile(.1),gain_q90=dist.quantile(.9),
               selected_lo=int((df[df.method=='readout'].selected_lo>0).sum()),
               selected_hi=int((df[df.method=='readout'].selected_hi>0).sum())))
    pd.DataFrame(rec).to_csv(root/'broad_summary.csv',index=False)
    count=unchanged=fall=0
    for f in (root/'v9').glob('*.json'):
        r=json.loads(f.read_bytes())
        for t in r['trials']:
            for key in ['r5_bet1','r5_bet2','r5_r1_bet1']:
                for v in t[key].values():
                    fall+=int(v['fallback_k1'])+int(v['fallback_k2'])
                    count+=2
    require(count==1920,'V9 count')
    print('V9 fallback',fall,count)
    g=[]
    for f in (root/'v10').glob('*.json'):
        r=json.loads(f.read_bytes())['results']
        for o in ['mean_mSD','mean_mass']:
            for method,v in r[o]['bet1_guard'].items():
                g.append(dict(cell=f.stem,obs=o,k=method,old=r[o]['bet1'][method]['w_mean'],**v))
    gt=pd.DataFrame(g)
    require(len(gt)==48,'V10 count')
    print('V10 fallback',gt.fallback_count.sum(),len(gt)*20)
    gt.to_csv(root/'guard_summary.csv',index=False)
    print('broad checks',len(b)+len(c),b.covered.sum()+c.covered.sum(),b['empty'].sum()+c['empty'].sum())
    print(pd.DataFrame(rec).query("view=='pf' and obs=='mean_mSD' and k==2").round(4).to_string(index=False))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
