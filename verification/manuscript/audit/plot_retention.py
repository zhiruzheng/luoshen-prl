"""Measured and predicted retained gains. Connect the two predictions for the same case."""
from plot_verified import *
from matplotlib.lines import Line2D
def draw():
    a=[q for q in read(out/'07/pilot_retention.csv') if q['study']=='V10.1']
    fig=plt.figure(figsize=(9.45,4.8))
    fig.text(.084,.945,'How much of the full-pair gain does redrawing pileup retain?',fontsize=11.4,weight='bold')
    for j,(prefix,lab) in enumerate([('pf','(a)    Particle flow'),('calo','(b)    Calorimeter')]):
        z=[r for r in a if r['cell'].startswith(prefix)]
        assert len(z)==12
        ax=fig.add_axes([.086+.49*j,.208,.391,.569])
        ma,mb=[100*np.mean([float(r[k+'_decision_error']) for r in z])for k in ['paired','pure_only']]
        ax.grid(axis='both')
        ax.set(xlim=(0,100),ylim=(0,100),xticks=range(0,101,20),yticks=range(0,101,20),xlabel='Pilot prediction (%)',ylabel='Measured retention (%)')
        ax.plot([0,100],[0,100],ls='--',lw=1.,c=grey)
        for v in z:
            h,x,y=[float(v[k])*100 for k in ['pure_only_raw','paired_raw','obs_fraction']]
            assert min(h,x,y)>=0 and max(h,x,y)<=100
            ax.plot([h,x],[y,y],lw=.75,c='#afbdc9',zorder=1)
            ax.scatter(h,y,c=orange,marker='^',s=24,edgecolor='white',lw=.4,zorder=2)
            ax.scatter(x,y,c=teal,marker='o',s=24,edgecolor='white',lw=.4,zorder=3)
            if v['obs']=='mean_mSD' and v['cell']=='pf_mu200':
                ax.annotate('PF 200, groomed mass',(x,y),xytext=(34,95),arrowprops={'arrowstyle':'-','lw':.7,'color':ink},ha='left',fontsize=6.6)
        ax.set_title(lab,weight='bold',fontsize=9.6,pad=16)
        ax.text(.01,1.025,f'Mean absolute error    {mb:.2f}  →  {ma:.2f} percentage points',fontsize=7.45,transform=ax.transAxes,color=ink)
    handles=[Line2D([],[],color=orange,marker='^',lw=0,label='Pure pileup term only'),Line2D([],[],color=teal,marker='o',lw=0,label='Pileup plus interaction'),Line2D([],[],color=grey,ls='--',lw=1,label='Exact prediction')]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.515,.063),markerfirst=True,handlelength=1.3,handletextpad=.5,fontsize=8)
    fig.text(.083,.035,'Historical S19 nominal closure. Each line joins predictions for one query and pileup setting. The two predictions share a 2,000-pair pilot.',fontsize=7.15,color=grey)
    finish(fig,out/'07/pilot_retention.png')
if __name__=='__main__':draw()
