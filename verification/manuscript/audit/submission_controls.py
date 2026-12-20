"""Generate the three-panel mechanism, raw-budget and cost check from ledgers."""
from plot_verified import *
from matplotlib.ticker import FormatStrFormatter
from lab import repo
where=repo/'paper'/'figures'
d=out/'08'
a=read(d/'projection.csv')
cases=read(d/'attempt_summary.csv')
all_trials=read(d/'attempt_trials.csv')
cost={r['method']:float(r['with_pilot_h']) for r in read(out/'07/cost_both_versions.csv')
    if r['basis']=='preselected' and r['mu']=='200'}
w={r['method']:float(r['history_w_mean']) for r in read(out/'07/S19_threeway.csv')
    if (r['dataset'],r['obs'],r['reg'])==('pf_mu200','mean_mSD','r1')}
fig=plt.figure(figsize=(7.15,2.68))
p,q,r=[fig.add_axes(rect) for rect in [(.082,.206,.218,.571),(.419,.206,.227,.571),(.749,.206,.235,.571)]]
for x,label in zip((.016,.351,.696),['(a)   Match the truth spectrum','(b)   Fix detector attempts','(c)   Charge the pilot']):
    fig.text(x,.925,label,fontsize=8.25,weight='bold')
for x,s in zip((.016,.351,.696),['Residual tilt within mass bins','32,000 attempts per method',r'PF mean $m_{\rm SD}$, pileup 200']):
    fig.text(x,.848,s,fontsize=7.2,color=grey)

labels=['mass_0.5','mass_1','mass_2','mass_5']
for typ,dy,col,sym,name in [('all',-.09,blue,'o','All'),('different_event',.09,teal,'^','Different event')]:
    u=[next(s for s in a if s['grid']==l and s['tilt']=='bootstrap' and s['mode']=='residual' and s['fold']==typ) for l in labels]
    v=[float(z['reco_matched']) for z in u]
    p.plot(np.arange(4)+dy,v,ls='none',color=col,marker=sym,ms=4.4,label=name)
p.set_xticks(range(4),['0.5','1','2','5'])
p.set_ylim(4.158,4.218);p.set_xlim(-.45,3.45)
p.set_yticks([4.16,4.18,4.20]);p.grid(axis='y')
p.set_xlabel('Truth bin width (GeV)',labelpad=2.1)
p.set_ylabel('Reconstructed gap (GeV)',labelpad=1.2)
p.legend(loc='lower left',bbox_to_anchor=(-.07,.955),ncol=2,columnspacing=.75,handletextpad=.18,handlelength=.9,borderpad=0,fontsize=6.3)
for i,h in enumerate(cases):
    y=4-i
    x=np.sort([float(v['diff']) for v in all_trials if (v['scenario'],v['cut'])==(h['scenario'],h['cut'])])
    assert len(x)==20
    off=np.array([0,.13,-.13,.22,-.22]*4)
    q.scatter(x,y+off,c='#83accc',s=6.5,edgecolors='none',alpha=.8)
    avg,lo,hi=[float(h[k]) for k in ('mean_GeV','mean_t_lo','mean_t_hi')]
    q.plot([lo,hi],[y,y],color=ink,lw=1.3)
    q.plot(avg,y,'D',ms=3.7,color=ink)
q.axvline(0,c=grey,lw=.8,ls=(0,(2,2)))
q.axhline(1.5,c='#bac8d4',lw=.6)
q.set_yticks([4,3,2,1,0],[x['cut']+'  '+x['scenario'] for x in cases])
q.tick_params(axis='y',length=0,pad=1.5,labelsize=6.7)
q.set_xlim(-.05,2.3);q.set_ylim(-.55,4.57);q.set_xticks([0,.5,1,1.5,2])
q.xaxis.set_major_formatter(FormatStrFormatter('%g'))
q.spines['left'].set_visible(False)
q.set_xlabel(r'$W_{\rm single}-W_{\rm pair}$ (GeV)',labelpad=2.1)
q.grid(axis='x')
q.text(0,.998,'20 blocks per setting',fontsize=6.6,color=grey,transform=q.transAxes,va='bottom')
r.set(xlim=(28,59),ylim=(11.7,15.05),xticks=[30,40,50],yticks=[12,13,14,15])
r.grid(axis='y')
r.set_ylabel('Width (GeV)',labelpad=1.0)
r.set_xlabel('Estimated core-hours',labelpad=2.1)
for name,key,x,y,label,marker,col in [
    ('single','k1_24k',31,14.58,'Single   14.65','s',grey),
    ('pu12','pu_12k',29.7,13.08,'Overlay   12.47','o',teal),
    ('production_eqtot','pu_eqtot',36.1,12.72,'Overlay   12.11','o',teal),
    ('full','full_12k',34,11.88,'Full   12.06','D',orange)]:
    xx,yy=cost[name],w[key]
    if name=='production_eqtot':
        r.plot(xx,yy,marker,color=col,mfc='none',ms=7.5,mec=teal,mew=1,zorder=5)
    else:r.plot(xx,yy,marker,color=col,ms=4.7,mec='white',mew=.5,zorder=4)
    r.annotate(label,xy=(xx,yy),xytext=(x,y),fontsize=6.55,ha='left',va='center',color=col,
        arrowprops=dict(arrowstyle='-',color=col,connectionstyle='arc3,rad=0.05',lw=.59,shrinkA=1.,shrinkB=2.7))
finish(fig,where/'figS6.png')
