"""Vector data to original PNG plots. Source data tables are bundled separately."""
from lab import *
os.environ['MPLCONFIGDIR']=str(root/'cache/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
where=root/'tmp'/'historical_plots'
where.mkdir(parents=True,exist_ok=True)
ink='#172d42';orange='#c05321';teal='#00776e';blue='#245b99';pale='#dceaf9';grey='#667687';red='#ab3544'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'axes.linewidth':.65,
        'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':7.,'ytick.labelsize':7.,'mathtext.fontset':'dejavusans',
        'legend.fontsize':7.,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titlesize':8.7,
        'axes.titleweight':'bold','axes.titlepad':7.,'axes.axisbelow':True,'xtick.major.size':3.,'ytick.major.size':3.,
        'grid.color':'#cdd8e0','grid.linewidth':.4,'legend.frameon':False,'savefig.facecolor':'white','savefig.dpi':330})
def finish(fig,f):
    fig.canvas.draw();r=fig.canvas.get_renderer()
    bb=fig.get_tightbbox(r);W,H=fig.get_size_inches()
    assert bb.xmin>=-.04 and bb.ymin>=-.04 and bb.xmax<=W+.05 and bb.ymax<=H+.05,(f,bb.bounds,(W,H))
    fig.savefig(f,dpi=320)
    fig.savefig(root/'tmp'/(f.stem+'_preview.png'),dpi=155)
    plt.close(fig)
def trial(upper,ratio,large=False):
    t=data('k2_delphes_showdown')['regimes']
    x=t[cases[3]]['trials'][0]
    y=np.array(x['theta_true'][:10]);r=np.asarray(t[cases[0]]['trials'][0]['theta_true'][:10])
    lo,hi=[np.array(x['LQM_W2_k2'][s][:10]) for s in ('lo_sim','hi_sim')]
    assert np.all((y>=lo)&(y<=hi)&(r>=lo)&(r<=hi)) and min(y)>0
    pts=[('Paired fit',x['mm_pt'][:10],None,None,teal,'^',-.16),
         ('OmniFold',x['of_pt'][:10],x['of_lo_sim_t0'][:10],x['of_hi_sim_t0'][:10],red,'o',.12)]
    if large:pts+=[('IBU',x['ibu_pt10'],x['ibu_lo_sim10'],x['ibu_hi_sim10'],blue,'s',.32)]
    edges=np.arange(11)-.5
    for ax,den in [(upper,np.ones(10)),(ratio,y)]:
        ax.stairs(hi/den,edges,baseline=lo/den,fill=True,color=pale)
        ax.stairs(hi/den,edges,baseline=None,color='#96b5d6',lw=.85)
        ax.stairs(lo/den,edges,baseline=None,color='#96b5d6',lw=.85)
        ax.stairs(r/den,edges,baseline=None,lw=1.2,ls=(0,(3.,1.9)),color=orange)
        ax.stairs(y/den,edges,baseline=None,lw=1.5,color=ink)
        for label,p,l,h,c,m,off in pts:
            p=np.array(p)
            if l is None:e=None
            else:e=np.asarray([p-l,h-p])/den
            ax.errorbar(np.arange(10)+off,p/den,yerr=e,markersize=3.3 if not large else 5.,linestyle='none',marker=m,color=c,mew=.75,
                        elinewidth=.95,capsize=1.7,zorder=5,markerfacecolor='white' if m=='s' else c)
        ax.set_xlim(-.5,9.5)
        ax.yaxis.grid(True)
    upper.set_ylim(0,max(hi)*1.20)
    upper.set_ylabel('Bin probability')
    upper.set_xticks(np.arange(10));upper.tick_params(labelbottom=False)
    upper.yaxis.set_major_locator(MultipleLocator(.10))
    ratio.set_ylim(0,np.ceil((hi/y).max()*2)/2+.15)
    ratio.set_yticks([0,1,2,3,4]);ratio.set_ylabel('Ratio to R4')
    labels=['0–20','20–28','28–36','36–44','44–52','52–62','62–72','72–84','84–98','≥98']
    ratio.set_xticks(np.arange(10),labels,rotation=0 if large else 42,ha='center' if large else 'right')
    ratio.set_xlabel('Particle-level jet mass bin (GeV)')
    keys=[Patch(facecolor=pale,edgecolor='#96b5d6',label='Paired KL box'),Line2D([0],[0],color=ink,lw=1.5,label='R4 truth'),Line2D([0],[0],color=orange,ls='--',lw=1.2,label='R1 truth')]
    keys+=[Line2D([0],[0],color=c,ls='',marker=m,markersize=4,markerfacecolor='white' if m=='s' else c,label=lab) for lab,_,_,_,c,m,_ in pts]
    if large:
        upper.legend(handles=keys,ncol=3,loc='upper right',columnspacing=1.2,handlelength=1.6,borderpad=.35,bbox_to_anchor=(1,1.013),fontsize=8.)
    else:
        upper.legend(handles=keys,ncol=1,loc='upper right',handlelength=1.5,fontsize=6.85,labelspacing=.43,borderaxespad=.13,bbox_to_anchor=(1.01,1.025))
    table(out/'04'/'full_scale_trial0.csv',[dict(bin=k,r4=y[i],r1=r[i],paired_kl_lo=lo[i],paired_kl_hi=hi[i],ratio_lo=lo[i]/y[i],
         ratio_hi=hi[i]/y[i],paired=x['mm_pt'][i],of=x['of_pt'][i],of_lo=x['of_lo_sim_t0'][i],of_hi=x['of_hi_sim_t0'][i],
         ibu=x['ibu_pt10'][i],ibu_lo=x['ibu_lo_sim10'][i],ibu_hi=x['ibu_hi_sim10'][i]) for i,k in enumerate(labels)])
def standalone():
    fig=plt.figure(figsize=(8.6,5.3))
    upper=fig.add_axes([.102,.43,.864,.465]);ratio=fig.add_axes([.102,.151,.864,.235])
    trial(upper,ratio,True)
    upper.set_title('S4   /   R4 trial 0     •     12,000 observations, 32,000 detector calls per method',fontsize=11)
    fig.text(.102,.027,'Unclipped ratio to the R4 bin probabilities. The paired fit and KL box use different estimators. The final bin is open.',fontsize=8,color=grey)
    finish(fig,out/'04'/'S4_trial0_full.png')
def old_comparison(fig):
    b=fig.add_axes([.653,.623,.321,.272])
    u=data('p0_p1_p2_ult_audit')
    q=u['block1_witness_audit']['by_radius']['B_0.465']['point_calibrated_SplitB']
    f=u['block5_omnifold_100boot']['wb_100boot_pt_cal']
    v=data('strict_lb_and_external_baselines')['pillar2_obu_coarse_on_witness_B']
    labels=['Truth','OmniFold','OBU-1D']
    for j,sign in enumerate(('minus','plus')):
        c=teal if j==0 else red
        m='o' if j==0 else 's'
        truth=q[f'eh_{sign}_selfnorm_GeV'];key='Q'+sign
        pt=f[key]['pt'];intv=f[key]['ci95_t'];obu=v['OBU_Coarse1D_on_'+key]
        b.axvline(truth,ls=':',lw=.8,color=c,alpha=.75)
        b.plot(truth,2,marker=m,ls='',color=c,ms=4.6)
        b.errorbar([pt],[1+(j-.5)*.31],xerr=[[pt-intv[0]],[intv[1]-pt]],marker=m,ms=3.6,color=c,capsize=2.2,lw=1.2)
        b.plot(obu,[(j-.5)*.31]*2,color=c,lw=1.7,marker='|',ms=5.)
        b.text(truth,2.28,('P− ' if j==0 else 'P+ ')+f'{truth:.2f}',ha='center',color=c,fontsize=6.7,
               bbox=dict(fc='white',ec='none',pad=.6))
    b.set_yticks([2,1,0],labels)
    b.set_xlim(42,51);b.set_xticks([42,44,46,48,50]);b.set_ylim(-.42,2.62)
    b.set_xlabel('Mean jet mass (GeV)',labelpad=1.5)
    fig.text(.541,.939,'(b)    Composition tilts, empirical radius 0.465',weight='bold',fontsize=8.5)
def matched_shifts(fig):
    b=fig.add_axes([.657,.625,.315,.214])
    rows=read(out/'witness'/'confirmation'/'mass_comparison.csv')
    for i,key in enumerate(('residual','mass_control')):
        q,=[r for r in rows if r['tilt']=='bootstrap' and r['mode']==key]
        assert int(q['n'])==179992
        for label,t,name,c,m in [('Particle level',.15,'truth',teal,'o'),('Reconstructed',-.15,'reco',orange,'s')]:
            x=float(q[name+'_GeV']);err=float(q[name+'_se'])
            y=1-i+t
            b.hlines(y,0,x,color=c,lw=1,alpha=.52)
            b.errorbar([x],[y],xerr=[err],color=c,marker=m,ms=3.9,capsize=2,lw=1.2,label=label if i==0 else None)
            b.text(x+.19,y,f'{x:.2f}',va='center',color=c,fontsize=7.25)
    b.legend(bbox_to_anchor=(.99,1.33),loc='upper right',ncol=2,fontsize=7.05,handletextpad=.2,columnspacing=1.4,borderaxespad=0)
    b.set_yticks([1,0],['Residual tilt','Mass tilt'])
    b.tick_params(axis='y',length=0,pad=5)
    b.set_xlim(0,5.55);b.set_ylim(-.45,1.48);b.set_xticks(range(6));b.grid(axis='x',alpha=.55)
    b.set_xlabel('Shift in mean jet mass (GeV)',labelpad=1.5)
    fig.text(.541,.939,'(b)    Response to two particle-level shifts',weight='bold',fontsize=8.5)
def fig1(original=False):
    fig=plt.figure(figsize=(8.8,4.38))
    a=fig.add_axes([.071,.465,.404,.434]);r=fig.add_axes([.071,.194,.404,.219])
    trial(a,r)
    a.set_title('(a)    R4 trial 0, 15% ZW',fontsize=8.5)
    if original:old_comparison(fig)
    else:matched_shifts(fig)
    t=data('witness_truth_genparticle_autopsy')['witnesses']['B_0.465']['truth_GenParticle_14']
    h=data('step1_autopsy_and_obs_k2')['part1a_witness_autopsy']['B_0.465']['reco_15D_indep_seed_Y2_shifts']
    metrics=[('Neutral hadrons',t['n_nhad_gen']),('Soft particles',t['n_soft2_gen']),('Neutral mass',t['m_neut_gen']),('Outer energy',t['f_outer05_gen']),
          ('Reco. neutral share',h['f_E_nhad']),('Reco. mass',h['Mass']),('Missing '+r'$p_T$',h['MET_mag'])]
    c=fig.add_axes([.695,.153,.279,.282])
    vv=[x['delta_in_sd'] for _,x in metrics];lab=[x for x,_ in metrics]
    k=np.arange(7)
    c.axvline(0,color=ink,lw=.7);c.axhline(3.5,ls=':',color='#8292a3',lw=.9)
    c.barh(k,vv,height=.62,color=[teal]*4+[orange]*3)
    c.set_yticks(k,lab);c.tick_params(axis='y',length=0)
    c.set_xlim(-.105,.226);c.set_ylim(6.6,-.6);c.set_xticks([-.1,0,.1,.2]);c.set_xlabel('Mean shift / nominal SD',labelpad=2.)
    for j,s in enumerate(vv):c.text(s+(.006 if s>=0 else -.006),j,f'{s:+.3f}',ha='left' if s>=0 else 'right',va='center',fontsize=6.1)
    fig.text(.541,.465,'(c)    Particle composition and reconstructed shifts',weight='bold',fontsize=8.5)
    finish(fig,out/'04'/'historical_composition.png' if original else where/'fig1_verified.png')
if __name__=='__main__':
    standalone();fig1(True);fig1()
