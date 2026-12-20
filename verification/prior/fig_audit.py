from common import *
import pandas as pd
from inpac_certifier_core import w1_binned
def fig1():
 jsd=data('k2_delphes_showdown');meta=jsd['meta'];bins=np.array(meta['bin_edges']);key=rnames()[3]
 tr=jsd['regimes'][key]['trials']
 a=lambda x:np.array(x)[:10]
 R=a(tr[0]['theta_true']);P=a(jsd['regimes'][rnames()[0]]['trials'][0]['theta_true'])
 assert round(max(.08,1.25*meta['div_audit'][key]['B_kl_6d']),4)==meta['budgets'][key]['B_kl']==.0979
 sysvec=a(meta['atlas_2gen_syst_bsm']['max_diff'])
 rows=[];long=[];s=pd.read_csv(ALT/'S56_seed_check_server.csv')
 for t in tr:
  i=t['trial'];ids=s[(s.trial==i)&(s.case==key)&(s.method=='k2')].iloc[0]
  assert np.array_equal(a(t['theta_true']),R)
  for m in ['LQM_W2_k2','Archival_k1','L2_W1_k2','OmniFold','IBU','PairedMM']:
   fit=None;lo=hi=None
   if m in t:
    lo=a(t[m]['lo_sim']);hi=a(t[m]['hi_sim'])
   else:
    k={'OmniFold':'of','IBU':'ibu','PairedMM':'mm'}[m];suffix='10' if k=='ibu' else ''
    fit=a(t[k+'_pt'+suffix])
    if k!='mm':lo=a(t[k+'_lo_sim'+suffix]);hi=a(t[k+'_hi_sim'+suffix])
    assert abs(w1_binned(fit,R,bins)-t['W1_'+k])<1e-8
   if lo is not None:assert (hi>=lo).all()
   for lab,truth in [('R4',R),('R1',P)]:
    r=dict(trial=i,method=m,reference=lab,sim_order32=ids.mc_order,obs_order12=ids.target_order)
    if fit is not None:r.update(W1_GeV=w1_binned(fit,truth,bins))
    if lo is not None:
     hit=(lo<=truth)&(truth<=hi)
     r.update(mean_bin_width_pp=100*(hi-lo).mean(),bins_hit=int(hit.sum()),all_ten=int(hit.all()))
    rows.append(r)
   for j in range(10):
    long.append(dict(trial=i,method=m,bin=j,edge=bins[j],R4=R[j],R1=P[j],fit=None if fit is None else fit[j],lo=None if lo is None else lo[j],hi=None if hi is None else hi[j]))
 write(HIST/'Fig1_all.csv',long);write(HIST/'Fig1_fit_and_boxes.csv',rows)
 df=pd.DataFrame(rows);summary=df.groupby(['reference','method']).agg({'mean_bin_width_pp':'mean','W1_GeV':'mean','all_ten':lambda v:v.sum(min_count=1)})
 summary.to_csv(HIST/'Fig1_summary.csv');print(summary)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,(ax,bx)=plt.subplots(2,1,figsize=(10,6.6),height_ratios=(1.55,1),sharex=True,layout='constrained')
 t=tr[0];x=np.arange(10);lo=a(t['LQM_W2_k2']['lo_sim']);hi=a(t['LQM_W2_k2']['hi_sim'])
 for y,div in [(ax,np.ones(10)),(bx,R)]:
  y.bar(x,(hi-lo)/div,bottom=lo/div,width=.85,color='#c8ddec',label='Paired KL box')
  y.plot(x,R/div,'o-',color='#00416c',lw=1.5,label='R4 truth')
  y.plot(x,P/div,'s--',color='#b25419',lw=1.5,label='R1 truth')
  y.plot(x-.12,a(t['mm_pt'])/div,'^',mfc='white',color='#006c55',label='Paired fit')
  of=a(t['of_pt'])/div
  y.vlines(x+.12,a(t['of_lo_sim'])/div,a(t['of_hi_sim'])/div,color='#802344',linewidth=1.6)
  y.plot(x+.12,of,'x',color='#802344',label='OmniFold & bootstrap')
  y.grid(axis='y',alpha=.22);y.set_axisbelow(True);y.margins(y=.08);y.spines[['top','right']].set_visible(False)
 ax.set_ylabel('Bin probability');bx.set_ylabel('Ratio to R4 truth')
 ax.legend(ncol=3,loc='upper right',fontsize=9,frameon=False)
 bx.set_xticks(x,[f'{int(l)}–{int(r)}' for l,r in zip(bins[:-2],bins[1:-1])]+['≥98'])
 bx.set_xlabel('Particle-level jet mass [GeV]   ·   equal display width per bin')
 ax.set_title('Run 2   /   R4 trial 0     •     simultaneous endpoints, full scale',loc='left',fontweight='bold',pad=10)
 fig.savefig(HIST/'Fig1_trial0.png',dpi=160)
 fig.savefig(HIST/'Fig1_trial0.svg')
if __name__=='__main__':fig1()
