"""Per-block displays. Points sharing an x-coordinate are never treated as independent methods."""
from plot_verified import *
from matplotlib.ticker import MaxNLocator
import collections
ds=out/'03'/'blocks'
def catalog(filename,keys):
    m=collections.defaultdict(list)
    for r in read(ds/filename):m[tuple(r[k] for k in keys.split())].append(r)
    return m
def one(x):
    v,=x
    return v
def draw():
    fig=plt.figure(figsize=(11.6,5.0))
    a=fig.add_axes([.115,.205,.312,.605]);b=fig.add_axes([.615,.205,.249,.605])
    mass=catalog('mass_intervals.csv','cut scenario')
    summaries=catalog('mass_summary.csv','cut scenario')
    w=catalog('W_trials.csv','cut tab scenario')
    wb=catalog('W_summary.csv','cut tab scenario')
    ranges=catalog('W_uncertainty.csv','cut tab scenario metric')
    def series(ax,level,values,mean,low,high,col):
        v=np.array([float(x) for x in values]);assert len(v)==20
        assert abs(v.mean()-mean)<1.e-8
        j=np.asarray([((k*7)%20-9.5)/43 for k in range(20)])
        ax.scatter(v,level+j,color=col,s=9,lw=0,alpha=.52,zorder=2)
        ax.hlines(level,low,high,color=ink,linewidth=1.65,zorder=3)
        ax.scatter([mean],[level],s=29,color=ink,marker='D',edgecolor='white',lw=.65,zorder=4)
    def base(ax,yticks,labels):
        ax.set_ylim(yticks[-1]+.52,-.52);ax.set_yticks(yticks,labels)
        ax.grid(axis='x');ax.axvline(0,color=ink,linewidth=.95)
        ax.tick_params(axis='y',length=0,pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        for y in yticks[1::2]:ax.axhspan(y-.49,y+.49,facecolor='#f4f7f9',zorder=0)
    mkeys=[('180','R1'),('180','R2'),('180','R4'),('210','R1'),('210','R4')]
    base(a,list(range(5)),['R1   180','R2   180','R4   180','R1   210','R4   210'])
    for j,key in enumerate(mkeys):
        group=sorted(mass[key],key=lambda x:int(x['trial']));q=one(summaries[key])
        series(a,j,[r['diff'] for r in group],float(q['estimate']),float(q['mean_lo']),float(q['mean_hi']),teal)
        a.text(1.03,j,q['wins']+'/20',transform=a.get_yaxis_transform(),va='center',fontsize=7.7,color=teal)
    a.set_xlim(left=min(-.15,a.get_xlim()[0]))
    a.set_xlabel('Single width minus paired width (GeV)',labelpad=5)
    a.text(1.03,1.025,'Wins',transform=a.transAxes,fontsize=7.2,fontweight='bold')
    choices=[(cut,v) for cut,v in [('180','ZW180'),('210','ZW210'),('180','ZW210'),('180','hardBG')]]
    labels=['180 / 180','210 / 210','180 / 210','180 / hard QCD']
    base(b,list(range(4)),labels)
    for i,key in enumerate(choices):
        cut,tag=key
        for tab,shift,col in [('7',-.192,teal),('10',.192,orange)]:
            q=one(wb[cut,tab,tag]);v=one(ranges[cut,tab,tag,'margin'])
            group=sorted(w[cut,tab,tag],key=lambda x:int(x['trial']))
            values=[100*float(x['margin']) for x in group]
            j=np.asarray([((k*7)%20-9.5)/67 for k in range(20)])
            b.scatter(values,i+shift+j,color=col,s=8,lw=0,alpha=.52,zorder=2)
            b.hlines(i+shift,100*float(v['mean_lo']),100*float(v['mean_hi']),color=ink,lw=1.5,zorder=3)
            b.scatter([100*float(v['estimate'])],[i+shift],s=24,color=col,marker='D',edgecolor='white',lw=.6,zorder=4)
            for x,k in [(1.069,'exclude'),(1.24,'joint_exclude'),(1.41,'pool_joint_exclude')]:
                b.text(x,i+shift,q[k],transform=b.get_yaxis_transform(),va='center',ha='center',color=col,fontsize=7.4)
    b.set_xlabel('Lower endpoint minus reference (percentage points)',labelpad=5)
    for x,k in [(1.069,'Point'),(1.24,'3.2k'),(1.41,'64k')]:b.text(x,1.025,k,transform=b.transAxes,ha='center',fontsize=7.2,fontweight='bold')
    fig.text(.049,.931,'(a)    Mean jet mass at equal readout budgets',fontsize=10,weight='bold')
    fig.text(.495,.931,'(b)    W scores and uncertainty in the reference',fontsize=10,weight='bold')
    fig.text(.049,.857,'Scenario and common generation threshold in GeV',fontsize=7.9)
    fig.text(.495,.857,'Background / substitution (GeV)',fontsize=7.9)
    fig.text(.743,.857,'S7   groomed',color=teal,weight='bold',fontsize=7.4)
    fig.text(.829,.857,'S10   ungroomed',color=orange,weight='bold',fontsize=7.4)
    fig.text(.049,.069,'Dots show 20 generated blocks per setting. Diamonds and lines mark means and 95% t intervals across blocks. Rows share inputs.',fontsize=7.6)
    fig.text(.049,.027,'Exclusions out of 20 use each block’s point reference or include uncertainty in a separate (3.2k) or pooled (64k) reference. Dots use the point reference.',fontsize=7.6)
    finish(fig,ds/'independent_comparison.png')
if __name__=='__main__':draw()
