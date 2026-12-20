"""Frozen comparison on the same view-one weights at truth and detector level."""
from plot_verified import *
def make():
    d=out/'witness'
    fig=plt.figure(figsize=(10.25,4.48))
    a=fig.add_axes([.10,.222,.355,.567]);b=fig.add_axes([.642,.222,.329,.567])
    fig.text(.054,.924,'Particle-level composition and the reconstructed signal',weight='bold',fontsize=11.3)
    fig.text(.10,.833,'(a)    Shift of the mean jet mass',weight='bold',fontsize=9.2)
    fig.text(.642,.833,'(b)    Detector-level discrimination',weight='bold',fontsize=9.2)
    gm=read(d/'moments_by_block.csv');res=[]
    for i,cut in enumerate([180,210]):
        q=[r for r in gm if int(r['cut'])==cut and r['tilt']=='bounded']
        assert len(q)==10
        def shift(rows,name):
            def mean(s):
                z=[r for r in rows if r['sign']==s]
                return sum(float(r[name]) for r in z)/sum(float(r['first'])for r in z)
            return mean('plus')-mean('minus')
        for j,(key,label,col) in enumerate([('first_h_GeV','Truth',blue),('first_m_reco','Reconstructed',teal)]):
            mean=shift(q,key)
            u=[shift([z for z in q if int(z['block'])==k],key) for k in range(13,18)]
            y=i*2+(-.39 if j==0 else .39)
            a.hlines(y,0,mean,linewidth=2,color=col,alpha=.65)
            a.scatter(u,y+np.linspace(-.19,.19,5),s=14,marker='o',c=col,alpha=.65,lw=0,zorder=2)
            a.scatter([mean],[y],s=34,marker='D',c=col,edgecolors='white',lw=.75,zorder=3)
            a.text(max(mean,max(u))+.13,y,f'{mean:.2f}',ha='left',va='center',color=col,fontsize=7.4,weight='bold')
            for k,v in enumerate(u):res.append(dict(cut=cut,quantity=label,block=k+13,block_shift=v,overall=mean))
        scores=read(d/f'critics_{cut}.csv')
        for k,tag in enumerate(['raw_mass','ridge','hgb','mlp','mass_tilt_control']):
            q,=[v for v in scores if v['tilt']=='bounded' and v['score']==tag]
            x=float(q['auc']);sd=float(q['se_auc'])
            color=[blue,teal][i]
            y=k+(-.15 if i==0 else .15)
            b.errorbar(x,y,xerr=1.96*sd,color=color,lw=1.05,marker=['o','s'][i],ms=4,capsize=2,
                label=f'{cut} GeV' if not k else None)
    a.set(xlim=(-.16,5.12),ylim=(2.84,-.84),xticks=range(6),yticks=[0,2],yticklabels=['180 GeV','210 GeV'],xlabel='Mean mass difference (GeV)')
    a.grid(axis='x');a.axvline(0,c=grey,lw=.7);a.tick_params(axis='y',length=0)
    a.legend(handles=[Line2D([],[],marker='D',lw=0,c=blue,label='Truth'),Line2D([],[],marker='D',lw=0,c=teal,label='Reconstructed')],
       ncol=2,loc='center',bbox_to_anchor=(.54,.51),handlelength=1.,handletextpad=.4,fontsize=7.)
    b.axvline(.5,c=grey,ls='--',lw=.9)
    b.axhspan(3.55,4.44,facecolor='#f3f6f8',zorder=0)
    b.set(xlim=(.494,.549),ylim=(4.5,-.5),xticks=[.5,.51,.52,.53,.54],yticks=range(5),
          yticklabels=['Reco. mass','Ridge','Boosted trees','MLP','Direct mass tilt'],xlabel='Weighted test AUC')
    b.grid(axis='x');b.tick_params(axis='y',length=0,pad=5)
    b.legend(loc='upper right',fontsize=7.)
    fig.text(.055,.080,'Weights use the first readout. Reconstructed quantities use the second. Dots in (a) are five evaluation blocks and diamonds are pooled differences.',fontsize=7.05,color=grey)
    fig.text(.055,.032,'Bars in (b) are ±1.96 simulation standard errors for a frozen score. The direct mass tilt provides a positive control with a similar particle-level gap.',fontsize=7.05,color=grey)
    table(d/'first_view_shifts.csv',res)
    finish(fig,d/'frozen_tilts.png')
if __name__=='__main__':make()
