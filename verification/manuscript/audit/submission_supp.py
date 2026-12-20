"""Supplemental plots, S1 to S5. Inputs are summary ledgers in the review archive."""
from plot_verified import ink,teal,blue,orange,pale,grey,red,plt,np,Line2D,where,read,out,root
from scipy.stats import spearmanr
from lab import repo
where=repo/'paper'/'figures'
import csv,gzip,itertools
plt.rcParams.update({'axes.labelsize':9.,'xtick.labelsize':8.,'ytick.labelsize':8.,'legend.fontsize':8.,
    'axes.spines.left':True,'font.size':8.,'lines.linewidth':1.45})
def canvas(a,b,H=2.98,y=.185,h=.61):
    fig=plt.figure(figsize=(7.1,H))
    ax=[fig.add_axes((x,y,.374,h)) for x in [.087,.602]]
    for x,t,p in zip([.026,.541],['(a)   '+a,'(b)   '+b],ax):
        fig.text(x,.925,t,weight='bold',fontsize=9.4)
        p.grid(axis='y')
    return fig,*ax
def done(fig,i):
    fig.canvas.draw()
    bb=fig.get_tightbbox(fig.canvas.get_renderer())
    W,H=fig.get_size_inches()
    assert bb.xmin>=-.005 and bb.ymin>=-.005 and bb.xmax<=W+.005 and bb.ymax<=H+.005,(i,bb.bounds,W,H)
    fig.savefig(where/f'figS{i}.png',dpi=420)
    fig.savefig(root/'tmp'/f'figS{i}_preview.png',dpi=135)
    plt.close(fig)
def leg(fig,items,y=.84):
    common=[Line2D([],[],c=c,ls=d,marker=m,markerfacecolor='white' if k=='Pileup alone' else c,markersize=4.,lw=1.35) for c,m,d,k in items]
    fig.legend(common,[k for c,m,d,k in items],ncol=len(items),loc='center',bbox_to_anchor=(.5,y),fontsize=8.2,
               handletextpad=.65,handlelength=2.15,columnspacing=2.2)
def s1():
    fig,a,b=canvas('Mean mass interval width','Exclusion of both fixed references',H=2.94,y=.184,h=.565)
    by={(float(x['B']),x['key']):float(x['recomputed']) for x in read(out/'08/frontier_check.csv')
        if x['obs']=='mean_mass' and x['source']=='retained_code'}
    grid=sorted({q[0] for q in by})
    assert len(grid)==8
    defs=[(grey,'o','--','Single'),(orange,'^',':','Split FLCI'),(blue,'D','--','Paired'),(teal,'s','-','Paired, three anchors')]
    for (color,mark,line,tag),m in zip(defs,['k1_pw','fl_sp','k2_pw','k2_sim3']):
        y=[by[r,'w_'+m] for r in grid]
        a.plot(grid,y,c=color,marker=mark,ls=line,ms=4.1,mec='white',mew=.38)
        counts=[by[r,'excl_both_'+('fl' if m=='fl_sp' else m)] for r in grid]
        b.plot(grid,counts,c=color,marker=mark,ls=line,ms=4.7,mec='white',mew=.35)
    for p in (a,b):
        p.set_xlim(.173,1.029);p.set_xticks([.2,.4,.6,.8,1.])
        p.set_xlabel('Pearson radius  '+r'$B$')
        for ix in [.376,.465]:p.axvline(ix,c='#9fb1bf',lw=.74,ls=':',zorder=1)
    a.set(ylim=(3.25,20.),yticks=[4,8,12,16,20],ylabel='Full width (GeV)')
    b.set(ylim=(-1.1,21.2),yticks=[0,5,10,15,20],ylabel='Exclusions in 20 splits')
    b.text(.502,16.85,r'$B=0.376$',fontsize=8.2,weight='bold')
    b.text(.502,14.25,'Single 2     Split FLCI 9',fontsize=7.8)
    b.text(.502,11.65,'Paired 19   Three anchors 17',fontsize=7.8)
    leg(fig,defs);done(fig,1)
def s2():
    fig,a,b=canvas('Mixture, 40 settings','Nominal closure, 24 settings',H=3.08,y=.188,h=.565)
    pilot=read(out/'07/rank40.csv')
    widths={(r['dataset'],r['obs'],r['method']):float(r['history_w_mean']) for r in read(out/'07/S19_threeway.csv') if r['reg']=='r1'}
    for ax in (a,b):
        pairs=[]
        for det,cl,m in [('pf',teal,'o'),('calo',blue,'s')]:
            xy=[]
            for r in pilot:
                if r['det']!=det:continue
                key=(r['det']+'_mu'+r['mu'],r['obs'])
                if ax==b and key+('full_12k',) not in widths:continue
                y=float(r['r4_replay']) if ax==a else 100*(1-widths[key+('full_12k',)]/widths[key+('k1_24k',)])
                xy.append((float(r['pilot_now']),y))
            pairs.extend(xy)
            ax.scatter(*zip(*xy),s=32,c=cl,marker=m,lw=.6,edgecolor='white',zorder=4)
        coef=spearmanr(*zip(*pairs)).statistic
        assert (len(pairs),round(coef,3))==((40,.826) if ax==a else (24,.583))
        ax.text(.04,.93,r'$r_s$ = '+f'{coef:.3f}',transform=ax.transAxes,va='top',weight='bold',fontsize=9.)
        ax.set(xlabel=r'Pilot noise-to-residual ratio  $\hat{\rho}$',xlim=(0.,2.12),xticks=[0.,.5,1,1.5,2],ylim=(-2.2,23.),yticks=[0,5,10,15,20])
        ax.axhline(0,c=grey,lw=.6)
        ax.set_ylabel('Full interval reduction (%)')
        assert all(0<=u<2.12 and -2.2<z<23 for u,z in pairs)
    leg(fig,[(teal,'o','','Particle flow'),(blue,'s','','Calorimeter')],.843)
    done(fig,2)
def s3():
    fig,a,b=canvas('Fixed event count','Matched computing cost',H=2.98,y=.19,h=.56)
    s=sorted((r for r in read(out/'08/stage_totals.csv') if r['view']=='pf' and r['obs']=='mean_mSD'),key=lambda r:int(r['mu']))
    assert len(s)==4
    defs=[(orange,'^',':','Shower only'),(teal,'s','-','Overlay only'),(blue,'o','--','Full pair')]
    for (c,m,l,t),k in zip(defs,['shower','pu','full']):
        a.plot([int(r['mu']) for r in s],[-float(r['refit_'+k+'_pct']) for r in s],c=c,ls=l,ms=5,label=t,marker=m,mec='white',mew=.5)
    a.set(ylabel='Reduction vs. single (%)',xlabel='Mean pileup',ylim=(-1.2,22.),yticks=[0,5,10,15,20],xticks=[0,40,100,140,200])
    a.text(.03,.94,'PF Soft Drop mass',transform=a.transAxes,va='top')
    a.legend(loc='lower center',bbox_to_anchor=(.49,1.006),ncol=3,borderaxespad=0.,columnspacing=.96,handlelength=1.35,fontsize=7.2,handletextpad=.45)
    q=[r for r in read(out/'08/cost_comparison.csv') if r['version']=='V10.1']
    assert len(q)==24
    vals=sorted([float(r['cost_matched_relative']) for r in q])
    assert sum(x<0 for x in vals)==9 and abs(np.mean(vals)-1.01286)<.0001
    idx=np.arange(1,25)
    b.bar(idx,vals,color=[teal if y<0 else orange for y in vals],width=.82)
    b.axhline(0,c=ink,lw=.76)
    b.set(ylim=(-2.15,7.55),yticks=[-2,0,2,4,6],xlim=(.22,24.78),xticks=[1,6,12,18,24],xlabel='Settings in order of width change',ylabel='Overlay vs. full width (%)')
    b.text(.04,.91,'Narrower in 9 of 24',transform=b.transAxes,weight='bold',va='top',color=teal)
    b.text(.04,.77,'Mean change +1.01%',transform=b.transAxes,va='top')
    b.text(.5,1.096,'Generation, shower and overlay included',transform=b.transAxes,ha='center',fontsize=7.65)
    done(fig,3)
def s4():
    f,a,b=canvas('PYTHIA, held-out events','HERWIG, same predictor',H=3.48,y=.154,h=.6)
    rows=read(out/'08/interaction_cells.csv')
    for ax,key in [(a,'Pythia8'),(b,'Herwig7')]:
        q=[r for r in rows if r['test']==key and int(r['mu'])>0]
        assert len(q)==30
        fl=lambda k:np.array([float(r[k]) for r in q])
        x=fl('test_pct');y=fl('pilot_B');z=fl('pilot_BplusInteraction')
        w=fl('pilot_direct')
        assert min(np.r_[x,y,z,w])>=-1. and max(np.r_[x,y,z,w])<=65.
        ax.set(xlim=(-2,67),ylim=(-2,67),xticks=np.arange(0,61,10),yticks=np.arange(0,61,10),
               xlabel='Measured share removed (%)',ylabel='Predicted share (%)')
        ax.set_aspect('equal',adjustable='box')
        ax.plot([0,65],[0,65],color=grey,lw=.75,ls='--')
        ax.vlines(x,y,z,color='#9eadba',lw=.75,zorder=1)
        ax.scatter(x,y,c='white',edgecolors=orange,s=16,marker='s',lw=.7,zorder=3)
        ax.scatter(x,z,c=teal,edgecolors='white',s=23,marker='o',lw=.45,zorder=4)
        ax.scatter(x,w,c=blue,s=14,marker='+',lw=.95,zorder=5)
        ax.text(.055,.93,'30 settings',transform=ax.transAxes,va='top',weight='bold')
    leg(f,[(orange,'s','','Pileup alone'),(teal,'o','','Pileup plus interaction'),(blue,'+','','Direct two-view estimate')],.84)
    done(f,4)
def s5():
    fig,a,b=canvas('PF mean Soft Drop mass','Exclusions of the PYTHIA reference',H=3.0,y=.191,h=.566)
    with gzip.open(out/'07/S22_replay.csv.gz','rt',encoding='utf8') as fh:
        rows=[r for r in csv.DictReader(fh) if (r['det'],r['obs'],r['reg'])==('pf','mean_mSD','alt_py8')]
    defs=[(grey,'s','-','Single'),(teal,'D','-','Overlay only'),(blue,'o','-','Full pair')]
    single=None
    for j,((c,mark,ls,tag),k) in enumerate(zip(defs,['k1_24k','pu_12k','full_12k'])):
        y=[];counts=[];sd=[]
        for m in (40,140,200):
            q=[r for r in rows if r['mu']==str(m) and r['method']==k]
            vals=[float(r['margin_1s']) for r in q]
            assert len(vals)==100 and sum(v>0 for v in vals)==sum(int(r['excl_1s']) for r in q)
            y.append(np.mean(vals));sd.append(np.std(vals,ddof=1))
            counts.append(sum(int(r['excl_1s']) for r in q))
        assert counts==[[56,0,0],[76,41,8],[95,68,15]][j]
        assert min(np.array(y)-sd)>-3.7 and max(np.array(y)+sd)<2.1
        pos=np.arange(3)+.255*(j-1)
        a.errorbar(pos,y,yerr=sd,marker=mark,c=c,ls='none',ms=5.,mec='white',mew=.45,capsize=2.6,lw=1.35)
        b.bar(pos,counts,color=c,width=.221)
        for u,val in zip(pos,counts):b.text(u,val+1.72,str(val),ha='center',fontsize=7.6,weight='bold',color=c)
    for p in (a,b):p.set(xlim=(-.56,2.56),xticks=np.arange(3),xticklabels=[40,140,200],xlabel='Mean pileup')
    a.axhline(0,color=ink,lw=.78,ls='--')
    a.set(ylim=(-3.7,2.1),yticks=[-3,-2,-1,0,1,2],ylabel='Mean lower margin (GeV)')
    b.set(ylim=(0,108),yticks=[0,25,50,75,100],ylabel='Exclusions in 100 splits')
    leg(fig,[(c,m,'',t) for c,m,_,t in defs],.839)
    done(fig,5)
if __name__=='__main__':
    assert __debug__
    for i,fn in enumerate((s1,s2,s3,s4,s5),1):
        fn()
        print(f'Figure S{i} rendered from supplied ledgers.')
