"""Submission panels. Numerical exports go to evidence/08 only."""
from plot_verified import *
from scipy.stats import spearmanr
from lab import repo
where=repo/'paper'/'figures'
import collections
reports=out/'08'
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

def matched_shifts(fig):
    b=fig.add_axes([.681,.608,.282,.237])
    rows=read(reports/'projection.csv')
    for i,(key,part) in enumerate([('residual',''),('residual','_matched'),('mass_control','')]):
        q,=[u for u in rows if u['tilt']=='bootstrap' and u['mode']==key and u['grid']=='mass_1' and u['fold']=='all']
        for label,t,name,c,m in [('Particle level',.185,'truth',teal,'o'),('Reconstructed',-.185,'reco',orange,'s')]:
            x=float(q[name+part]);err=float(q[name+part+'_se'])
            y=2-i+t
            b.hlines(y,0,x,color=c,lw=1,alpha=.55)
            b.errorbar(x,y,xerr=err,color=c,marker=m,ms=3.9,capsize=2,lw=1.05,label=label if i==0 else None)
            b.text(x+.22,y,f'{x:.2f}',va='center',color=c,fontsize=7.4)
    b.legend(bbox_to_anchor=(1.02,1.3),loc='upper right',ncol=2,fontsize=7.3,handletextpad=.19,columnspacing=1.16,borderaxespad=0)
    b.set_yticks([2,1,0],['Residual tilt','Same spectrum','Mass tilt'])
    b.tick_params(axis='y',length=0,pad=4,labelsize=7.8)
    b.set_xlim(0,5.85);b.set_ylim(-.46,2.43);b.set_xticks(range(6));b.grid(axis='x',alpha=.55)
    b.set_xlabel('Mean mass shift (GeV)',labelpad=1.5)
    fig.text(.533,.94,'(b)    Holding the mass spectrum fixed',weight='bold',fontsize=8.6)
def fig1():
    fig=plt.figure(figsize=(8.8,4.38))
    a=fig.add_axes([.071,.465,.404,.434]);r=fig.add_axes([.071,.194,.404,.219])
    trial(a,r)
    a.set_title('(a)    R4 trial 0, 15% ZW',fontsize=8.5)
    matched_shifts(fig)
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
    fig.text(.533,.451,'(c)    Particle content and measured features',weight='bold',fontsize=8.5)
    finish(fig,where/'fig1.png')
def header(ax,label,title):
    ax.text(0,1.22,'('+label+')    '+title,transform=ax.transAxes,weight='bold',fontsize=9.2,ha='left')
def setup(positions):
    fig=plt.figure(figsize=(10.45,3.46))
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
    finish(fig,where/'fig2.png')
def figure3():
    fig,a,b,c=setup([(.056,.227),(.359,.226),(.754,.225)])
    g=data('q4_info_limit_audit')['observables']['mean_mass']
    z=data('final_closures')['closure_B_micro_features_12k']
    vals=[]
    header(a,'a','Bridge family')
    a.text(0,1.087,'23,999 evaluation pairs',transform=a.transAxes,color=grey,fontsize=7.4)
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
    c.text(-.48,1.22,'(c)   Two distinct bounds',transform=c.transAxes,weight='bold',fontsize=9.2)
    labels=['Jensen upper','Paired upper','Model lower']
    c.axhspan(1.58,2.54,color='#f3f4f7',zorder=0);c.grid(axis='x')
    comp=read(out/'05/prospective/two_sided.csv')
    toy=read(reports/'gaussian_bounds.csv')
    for rad,off,col,mark in [('0.465',-.145,blue,'o'),('0.376',.145,teal,'s')]:
        val=[float(next(z['upper_GeV'] for z in comp if z['B']==rad and z['arm']==k)) for k in ('Jensen','zero')]
        val.append(float(next(z['analytic_clipped_bound'] for z in toy if z['B']==rad)))
        yy=np.arange(3)+off
        c.hlines(yy,0,val,color=col,lw=1.35,zorder=2)
        c.scatter(val,yy,c=col,s=24,lw=0,marker=mark,label='$B='+rad+'$',zorder=3)
        for i,num in enumerate(val):
            c.text(num+.32,yy[i],f'{num:.2f}',va='center',ha='left',color=col,fontsize=7.8)
            vals.append(dict(panel='c',label=labels[i],metric='B='+rad,value_GeV=num))
    c.set(xlim=(0,9.3),ylim=(2.58,-.53),yticks=range(3),yticklabels=labels,xlabel='Mass scale (GeV)')
    c.tick_params(axis='y',length=0,pad=4)
    c.legend(ncol=2,loc='lower center',bbox_to_anchor=(.39,1.03),columnspacing=1.2,handletextpad=.1,fontsize=7.6)
    table(reports/'figure3.csv',vals)
    finish(fig,where/'fig3.png')
def group(a,names):
    ret=collections.defaultdict(list)
    for r in a:ret[tuple(r[k] for k in names.split())].append(r)
    return ret
def fmean(v,k):
    return np.mean([float(a[k]) for a in v])
def compare():
    d=out/'03'
    a=group(read(out/'01/matched_summary.csv'),'case arm')
    fig=plt.figure(figsize=(9.1,3.52))
    left=fig.add_axes([.109,.181,.318,.61])
    right=fig.add_axes([.645,.181,.300,.61])
    left.set_title('(a)   Mean mass, aligned splits',loc='left',pad=26)
    right.set_title('(b)   Signal cuts and reference uncertainty',loc='left',pad=26)
    i=np.arange(6)
    left.xaxis.grid(True)
    left.axhspan(4.5,5.5,color='#f4f6f8',zorder=-2)
    for key,label,off,col,marker in [('k1','Single',-.21,grey,'s'),('flci_split','Split FLCI',0,orange,'^'),('k2','Paired',.21,teal,'o')]:
        means=[float(a[t,key][0]['mean_width']) for t in cases]
        left.scatter(means,i+off,color=col,marker=marker,s=18,label=label,zorder=4)
    for j,c in enumerate(cases):
        x=float(a[c,'k1'][0]['mean_width']);y=float(a[c,'k2'][0]['mean_width'])
        left.plot([x,y],[j-.21,j+.21],c='#b1c7cb',linewidth=.95)
        left.text(15.82,j,f'{100*(1-y/x):.1f}%',va='center',ha='right',fontsize=7.,color=teal)
    left.set_xlim(5.6,16);left.set_xticks([6,8,10,12,14])
    left.text(.985,1.027,'Gain',transform=left.transAxes,ha='right',va='bottom',color=teal,fontsize=6.9,weight='bold')
    left.set_ylim(5.5,-.5)
    left.set_yticks(i,['R1   Closure','R2   A14','R3   Herwig','R4   15% ZW','R5   JES','R5   CRN'])
    left.tick_params(axis='y',length=0)
    left.set_xlabel('Mean interval width (GeV)')
    left.legend(loc='lower left',bbox_to_anchor=(-.045,1.),ncol=3,borderaxespad=0.,handlelength=1.,handletextpad=.37,columnspacing=1.35,fontsize=6.9)
    select=[('180','ZW180'),('180','ZW210'),('210','ZW180'),('210','ZW210'),('180','hardBG'),('180','sameBG')]
    display=['180 / 180','180 / 210','210 / 180','210 / 210','180 / hard QCD','180 / same QCD']
    right.set_ylim(5.5,-.5);right.set_xlim(-5.45,2.05);right.set_xticks([-5,-4,-3,-2,-1,0,1,2])
    right.set_yticks(i,display);right.tick_params(axis='y',length=0);right.xaxis.grid(True)
    right.axvline(0,color=ink,linewidth=.8)
    right.axhspan(3.5,5.5,color='#f4f6f8',zorder=-2)
    export=[]
    q=[a for a in read(reports/'quota_trials.csv') if a['scale']=='as_released']
    for t,col,name,off,m in [(7,teal,'S7   groomed',-.16,'o'),(10,orange,'S10   ungroomed',.16,'^')]:
        for j,(cut,ctrl) in enumerate(select):
            a=[z for z in q if z['cut']==cut and z['scenario']==ctrl and z['table']==str(t)]
            assert len(a)==20
            v=np.array([float(r['weighted_margin']) for r in a]);count=np.sum(v>0)
            assert all((float(r['weighted_margin'])>0)==bool(int(r['weighted_exclude'])) for r in a)
            assert v.min()>right.get_xlim()[0] and v.max()<right.get_xlim()[1],(t,j,v.min(),v.max())
            right.plot([v.min(),v.max()],[j+off]*2,lw=1.35,color=col,alpha=.81)
            right.scatter([v.mean()],[j+off],c=col,s=16,marker=m,label=name if j==0 else None,zorder=5)
            right.text(1.018,j+off,f'{count:2d}/20',transform=right.get_yaxis_transform(),color=col,va='center',ha='left',fontsize=7.1)
            export.append(dict(query=t,cut=cut,source=ctrl,min_pp=v.min(),mean_pp=v.mean(),max_pp=v.max(),count=count))
    right.set_xlabel('Lower margin (percentage points)')
    right.text(1.017,1.027,'Excl.',transform=right.transAxes,ha='left',va='bottom',color=ink,fontsize=7.,weight='bold')
    right.legend(loc='lower left',bbox_to_anchor=(-.04,1.),ncol=2,borderaxespad=0.,handlelength=1.,handletextpad=.36,columnspacing=.85,fontsize=7.25)
    table(reports/'figure4.csv',export)
    finish(fig,where/'fig4.png')
if __name__=='__main__':
    plt.rcParams.update({'axes.labelsize':8.5,'xtick.labelsize':7.55,'ytick.labelsize':7.55})
    fig1()
    plt.rcParams.update({'axes.labelsize':9.15,'xtick.labelsize':8.2,'ytick.labelsize':8.2})
    figure2();figure3()
    plt.rcParams.update({'axes.labelsize':8.5,'xtick.labelsize':7.65,'ytick.labelsize':7.7})
    compare()
