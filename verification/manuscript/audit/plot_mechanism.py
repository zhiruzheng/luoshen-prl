"""Verified figures 2 and 3. Read the frozen result objects and the event-based S19 ledger."""
from plot_verified import *
from scipy.stats import spearmanr
def header(ax,label,title):
    ax.text(0,1.22,'('+label+')    '+title,transform=ax.transAxes,weight='bold',fontsize=9.2,ha='left')
def setup(positions):
    fig=plt.figure(figsize=(10.9,3.35))
    a,b,c=[fig.add_axes([left,.184,wi,.620]) for left,wi in positions]
    return fig,a,b,c
def figure2():
    fig,a,b,c=setup([(.059,.285),(.427,.237),(.742,.246)])
    pts=read(out/'07'/'Figure2_points.csv')
    assert len(pts)==75
    corr=spearmanr([float(k['rho']) for k in pts],[float(k['gain']) for k in pts]).statistic
    assert .946<corr<.947
    header(a,'a','Pairing and detector noise')
    spec=[('Run2','Run 2','o',orange),('Phase2','Phase II','v','#846597'),('calo','G4 Calo','s',blue),('pf','G4 PF','D',teal)]
    for key,label,mark,col in spec:
        t=[k for k in pts if k['group']==key]
        a.scatter([float(x['rho']) for x in t],[float(x['gain']) for x in t],s=21,marker=mark,
                  color=col,edgecolor='white',lw=.35,label=label,zorder=3)
    u=np.linspace(0,1.2,200)
    a.plot(u,100*(1-(1+u)**(-.5)),ls='--',lw=1.15,color=grey,zorder=2)
    a.text(.695,25.7,'Residual only',color=grey,fontsize=6.7,rotation=22)
    a.axhline(0,c=ink,lw=.7);a.grid(axis='y')
    a.set(xlim=(-.032,1.2),ylim=(-3,37),xlabel=r'Noise-to-residual ratio  $\rho$',ylabel='Full interval reduction (%)')
    a.text(1.16,1.9,r'$r_s=$'+f'{corr:.3f}',ha='right',color=ink,fontsize=7.6)
    a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.05,.992),columnspacing=1.25,handletextpad=.25,handlelength=1.4,fontsize=6.65)
    header(b,'b','Residual components')
    fa=data('v9_geant4_closure')['part2_anova_and_pilot']['full_anova_py8']
    mm=[0,40,140,200];x=np.arange(4)
    dd=[dict(mu=i,**{k:fa[f'pf_mu{i}_mean_mSD'][k+'_pct'] for k in ('A','VS','VB','VSB')}) for i in mm]
    table(out/'07/Fig2_moments.csv',dd)
    base=np.zeros(4)
    for key,l,col,tc in [('A','A','#c5d5e3',ink),('VS','S',blue,'white'),('VB','B',teal,'white'),('VSB','SB',orange,'white')]:
        v=np.array([r[key] for r in dd])
        b.bar(x,v,bottom=base,width=.7,color=col,label='$'+('V_{'+l+'}' if key!='A' else 'A')+'$',edgecolor='white',linewidth=.45)
        for j,value in enumerate(v):
            if value>=5:
                b.text(j,base[j]+value/2,f'{value:.1f}',ha='center',va='center',color=tc,fontsize=5.95 if value<7.5 else 6.7)
        base+=v
    assert np.allclose(base,100,rtol=0,atol=.0001)
    b.set(xticks=x,xticklabels=mm,ylim=(0,100),yticks=[0,25,50,75,100],ylabel='Share of residual second moment (%)',xlabel='Mean pileup')
    b.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.03),columnspacing=.93,handlelength=1.15,handletextpad=.4,fontsize=7.)
    header(c,'c','Width reduction retained')
    ss=read(out/'07'/'S19_production_reaggregated.csv')
    rr=[]
    for m in mm[1:]:
        z={r['method']:float(r['w_mean']) for r in ss if r['obs']=='mean_mSD' and r['reg']=='r1' and r['mu']==str(m) and r['det']=='pf'}
        k,f,p=[z[n] for n in ['k1_24k','full_12k','pu_12k']]
        rr.append(dict(mu=m,single=k,full=f,pu=p,gain_full=100*(k-f)/k,gain_pu=100*(k-p)/k,retained=100*(k-p)/(k-f)))
    table(out/'07/Fig2_retention.csv',rr)
    x=np.arange(3)
    for key,col,shift,name in [('gain_full',blue,-.18,'Full pair'),('gain_pu',teal,.18,'Pileup only')]:
        v=[r[key] for r in rr]
        c.bar(x+shift,v,width=.333,color=col,label=name)
        for j,y in enumerate(v):
            c.text(j+shift,y-.47,f'{y:.1f}',color='white',ha='center',va='top',fontsize=6.55)
    for j,r in enumerate(rr):
        c.text(j,max(r['gain_full'],r['gain_pu'])+.62,f"{r['retained']:.1f}%",ha='center',weight='bold',fontsize=7.6)
    c.set(xticks=x,xticklabels=mm[1:],ylim=(0,21),yticks=[0,5,10,15,20],ylabel='Reduction vs. single (%)',xlabel='Mean pileup')
    c.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.04),columnspacing=1.,handlelength=1.2,handletextpad=.4,fontsize=7.)
    c.grid(axis='y')
    finish(fig,where/'fig2_verified.png')
def figure3():
    fig,a,b,c=setup([(.056,.227),(.359,.226),(.754,.225)])
    g=data('q4_info_limit_audit')['observables']['mean_mass']
    z=data('final_closures')['closure_B_micro_features_12k']
    pl=data('strict_lb_and_external_baselines')
    ult=data('p0_p1_p2_ult_audit')['block1_witness_audit']
    vals=[]
    header(a,'a','Bridge family')
    a.text(0,1.087,'47,999 simulated pairs',transform=a.transAxes,color=grey,fontsize=7.4)
    classes=['rung1_1D_spline','rung2_6D_additive_spline','rung3_6D_universal_kernel','rung4_6D_landweber_gbdt']
    y=[g[x]['sd_hepmc_unbiased'] for x in classes]
    a.grid(axis='y')
    a.plot(y,'-o',c=blue,lw=1.35,ms=5)
    for i,v in enumerate(y):
        a.text(i,v+.06,f'{v:.2f}',color=blue,ha='center',fontsize=7.6)
        vals.append(dict(panel='a',label=classes[i],metric='residual_sd',value_GeV=v))
    a.set(ylim=(5.8,6.67),xlim=(-.45,3.45),xticks=range(4),xticklabels=['1D\nspline','6D\nadditive','6D\nRBF','6D\ntrees'],ylabel='Residual SD (GeV)')
    header(b,'b','Measured information')
    b.grid(axis='y')
    x=['baseline_6D','mid_10D','full_15D']
    for key,label,col,spacing,marker in [('sd_hepmc_GeV','Residual SD',blue,.14,'o'),('witness_B_gap_B0465_GeV','Mass gap',teal,-.30,'s')]:
        y=[z[u][key] for u in x]
        b.plot(y,'-'+marker,c=col,lw=1.2,label=label,ms=4.6)
        for i,v in enumerate(y):
            b.text(i,v+spacing,f'{v:.2f}',ha='center',color=col,fontsize=7.3)
            vals.append(dict(panel='b',label=x[i],metric=key,value_GeV=v))
    b.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.03),columnspacing=1.,handlelength=1.3,handletextpad=.45,fontsize=7.)
    b.set(xticks=range(3),xticklabels=['6D\nbase','10D\n+ cal., MET','15D\n+ tracks, PF'],xlim=(-.38,2.38),ylim=(3.25,6.65),ylabel='Mass scale (GeV)')
    c.text(-.56,1.22,'(c)    Interval, diagnostics and model bound',transform=c.transAxes,weight='bold',fontsize=9.2)
    labels=['Paired interval','Rescaled diagnostic','Empirical tilt gap','Model lower bound*']
    p1=pl['pillar1_strict_lower_bounds']['exact_continuous_calibrated_CMS_LB'];p2=pl['pillar2_fair_external_baselines_20tr']
    c.axhspan(.57,1.43,color='#f3f4f7',zorder=0);c.grid(axis='x')
    for v,reg,k,off,col,mark in [(.465,cases[3],'B0465',-.15,blue,'o'),(.376,cases[0],'B0376',.15,teal,'s')]:
        val=[p2[reg]['Luoshen_16kx2_nonasymp_GeV'],ult['exact_24k_split_weak_duals'][f'B_{v}']['nonneg_dual_GeV'],
           ult['by_radius'][f'B_{v}']['point_calibrated_SplitB']['gap_selfnorm_w1_GeV'],
           p1[k]['exact_chi2_ball_LB']['strict_LB_TV0_all_nQ_GeV']]
        yy=np.arange(4)+off
        c.hlines(yy,0,val,color=col,lw=1.2,zorder=2)
        c.scatter(val,yy,c=col,s=22,lw=0,marker=mark,label='$B='+f'{v:.3f}'+'$',zorder=3)
        for i,num in enumerate(val):
            c.text(num+.31,yy[i],f'{num:.2f}',va='center',ha='left',color=col,fontsize=7.)
            vals.append(dict(panel='c',label=labels[i],metric='B='+str(v),value_GeV=num))
    c.set(xlim=(0,9.4),ylim=(3.47,-.48),yticks=range(4),yticklabels=labels,xlabel='Mass scale (GeV)')
    c.tick_params(axis='y',length=0,pad=5)
    c.legend(ncol=2,loc='lower center',bbox_to_anchor=(.33,1.03),columnspacing=1.2,handletextpad=.1,fontsize=7.)
    table(out/'05/Fig3_values.csv',vals)
    finish(fig,where/'fig3_verified.png')
if __name__=='__main__':figure2();figure3()
