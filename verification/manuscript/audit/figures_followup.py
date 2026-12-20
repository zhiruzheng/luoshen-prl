"""Additional manuscript panels from the audit ledgers (PNG only)."""
from plot_verified import *
import collections
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle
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
    right.set_title('(b)   Signal selection and fixed reference',loc='left',pad=26)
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
    select=['zw210','zw210w','zw180','zw180w','fresh','hard']
    display=['210, default','210, Z window','180, default','180, Z window','180, other seeds','Harder Z+jets']
    right.set_ylim(5.5,-.5);right.set_xlim(-4.8,2.2);right.set_xticks([-4,-3,-2,-1,0,1,2])
    right.set_yticks(i,display);right.tick_params(axis='y',length=0);right.xaxis.grid(True)
    right.axvline(0,color=ink,linewidth=.8)
    right.axhspan(4.5,5.5,color='#f4f6f8',zorder=-2)
    export=[]
    for t,col,name,off,m in [(7,teal,'S7   groomed',-.16,'o'),(10,orange,'S10   ungroomed',.16,'^')]:
        for j,ctrl in enumerate(select):
            a=read(d/f'splits/release_1_1_{ctrl}_{t}.csv')
            v=np.array([float(r['margin_own']) for r in a])*100;count=np.sum(v>0)
            assert all((float(r['margin_own'])>0)==bool(int(r['exclude_own'])) for r in a)
            right.plot([v.min(),v.max()],[j+off]*2,lw=1.35,color=col,alpha=.81)
            right.scatter([v.mean()],[j+off],c=col,s=16,marker=m,label=name if j==0 else None,zorder=5)
            right.text(1.018,j+off,f'{count:2d}/20',transform=right.get_yaxis_transform(),color=col,va='center',ha='left',fontsize=6.6)
            export.append(dict(query=t,source=ctrl,min_pp=v.min(),mean_pp=v.mean(),max_pp=v.max(),count=count))
    right.set_xlabel('Lower endpoint minus reference (pp)')
    right.text(1.017,1.027,'Excl.',transform=right.transAxes,ha='left',va='bottom',color=ink,fontsize=6.9,weight='bold')
    right.legend(loc='lower left',bbox_to_anchor=(-.04,1.),ncol=2,borderaxespad=0.,handlelength=1.,handletextpad=.36,columnspacing=.85,fontsize=6.9)
    table(d/'margin_points.csv',export)
    finish(fig,where/'fig4_verified.png')
def cost_graph():
    p=out/'07';vals=read(p/'S19_threeway.csv')
    cost=[r for r in read(p/'cost_both_versions.csv') if r['mu']=='200' and r['basis']=='preselected']
    times={v['method']:v for v in cost}
    v={z['method']:z for z in vals if z['reg']=='r1' and z['obs']=='mean_mSD' and z['dataset']=='pf_mu200'}
    fig=plt.figure(figsize=(8.65,3.52))
    ax=fig.add_axes([.15,.194,.35,.596]);r=fig.add_axes([.61,.194,.347,.596])
    k=['k1_24k','full_12k','pu_12k','pu_eqcpu'];desc=['Single','Full pair','Pileup only','Pileup only']
    suffix=['24,000','12,000','12,000','23,281']
    keys=['single','full','pu12','production_eqcpu']
    means=[float(v[z]['w_mean']) for z in k];i=np.arange(4)
    colors=[grey,blue,teal,teal]
    ax.set_yticks(i,[a+'\n'+b+' events' for a,b in zip(desc,suffix)])
    r.set_yticks(i,['']*4)
    for a in [ax,r]:
        a.set_ylim(3.45,-.55);a.xaxis.grid(True);a.tick_params(axis='y',length=0)
        a.axhspan(1.54,2.46,color='#eff7f7',zorder=-2)
    ax.set_xlim(11.45,15.65);ax.set_xticks([12,13,14,15]);ax.set_xlabel('Interval width (GeV)')
    ax.axvline(means[1],ls=':',color=blue,lw=.9)
    ax.set_title('(a)    Mean Soft Drop mass',pad=10)
    r.set_xlim(0,65);r.set_xticks([0,10,20,30,40,50,60]);r.set_xlabel('Estimated core-hours')
    r.set_title('(b)    Generation and detector cost',pad=10)
    for j,(c,w) in enumerate(zip(colors,means)):
        ax.plot([w],[j],marker='o',color=c,ms=5.)
        ax.text(w+.13,j,f'{w:.3f}',color=c,ha='left',va='center',fontsize=7.5)
        a=float(times[keys[j]]['marginal_h']);b=float(times[keys[j]]['pilot_h'])
        r.barh(j,a,color=c,height=.48)
        r.barh(j,b,left=a,color='#c1cdd9',height=.48)
        r.text(a-.75,j,f'{a:.1f}',ha='right',va='center',color='white',weight='bold',fontsize=7.3)
        r.text(a+b+1,j,f'{a+b:.1f}',color=ink,va='center',fontsize=7.4)
    fig.text(.15,.925,'PF    /    Mean pileup 200    /    100 overlapping closure splits',size=10,weight='bold')
    fig.text(.15,.028,'Dot positions use archived S19 means. Pale bar segments add a fresh crossed pilot. The common minimum-bias library is held fixed.',color=grey,fontsize=7.)
    finish(fig,p/'S19_budget.png')
def ranking():
    fig=plt.figure(figsize=(8.8,3.65))
    a=fig.add_axes([.084,.202,.382,.623]);b=fig.add_axes([.584,.202,.382,.623])
    z=read(out/'07'/'Figure2_points.csv');h=read(out/'07'/'rank40.csv')
    styles=[('Run2','Run 2',orange,'o'),('Phase2','Phase II','#9369a8','v'),('calo','G4 Calo',blue,'s'),('pf','G4 PF',teal,'D')]
    for ax,data_,xk,yk,xmax,st in [(a,z,'rho','gain',1.1,'group'),(b,h,'rho_now','r4_replay',1.1,'det')]:
        if ax is b:xk='pilot_now'
        maxx=max(float(q[xk]) for q in data_)
        x=np.linspace(0,maxx*1.07,200);p=100*(1-1/np.sqrt(1+x))
        ax.plot(x,p,color='0.4',lw=.95,ls='--');ax.axhline(0,color=ink,lw=.6)
        for k,lab,c,m in styles:
            arr=[q for q in data_ if q[st]==k]
            if not arr:continue
            ax.scatter([float(q[xk]) for q in arr],[float(q[yk]) for q in arr],marker=m,s=20,color=c,edgecolors='white',linewidths=.4,label=lab,zorder=4)
        ax.yaxis.grid(True);ax.set_xlim(-maxx*.025,maxx*1.07)
        ax.set_ylim(min(-4,min(float(q[yk]) for q in data_)-1),max(p.max()+3,26))
        ax.set_xlabel('Noise-to-residual ratio  '+(r'$\rho$' if ax is a else r'$\widehat{\rho}_{\rm pilot}$'))
        ax.set_ylabel('Full interval reduction (%)')
        ax.legend(loc='upper left',ncol=2,columnspacing=1.,handletextpad=.25,fontsize=6.7)
    a.set_title(r'(a)    75 settings, $r_s=0.946$')
    b.set_title(r'(b)    40 settings, disjoint pilot, $r_s=0.826$')
    fig.text(.084,.038,'Dashed curves show the fixed-bridge residual formula. They omit the data and simulation terms of the full interval.',color=grey,fontsize=7.4)
    finish(fig,out/'07'/'rank_diagnostics.png')
if __name__=='__main__':
    compare();cost_graph();ranking()
