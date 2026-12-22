from pathlib import Path
import csv,json,math,sys,hashlib
import numpy as np
import pandas as pd
def stat(t):return pd.read_csv(root.parent/'tables'/(t+'.csv'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
if not __debug__:raise RuntimeError("Do not disable validation with -O.")
root=Path(__file__).resolve().parents[1]/'records/studies/plots'
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
D=json.loads((root/'plot_data.json').read_bytes())
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ink='#171D24'; blue='#175DA5'; orange='#B3450A'; teal='#007565'
purple='#705692'; gray='#586673'; soft='#EFF3F6'; pale='#BBCDDC'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'text.color':ink,'axes.labelcolor':ink,
 'axes.edgecolor':ink,'axes.linewidth':.85,'axes.labelpad':3.1,'xtick.color':ink,'ytick.color':ink,
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'xtick.major.size':3.7,'ytick.major.size':3.7,'xtick.major.pad':3.2,'ytick.major.pad':3.2,
 'xtick.labelsize':8.65,'ytick.labelsize':8.65,'mathtext.fontset':'dejavusans',
 'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'LS-letter-20261221',
 'legend.frameon':False,'lines.solid_capstyle':'round','axes.unicode_minus':True})
def panel(fig,x,label,desc):
    fig.text(x,.939,'('+label+')',va='center',ha='left',fontsize=10.8,fontweight='bold')
    fig.text(x+.031,.939,desc,va='center',ha='left',fontsize=10.65,fontweight='semibold')
def mark(hue,m,name,openmark=False,ls='none'):
    return Line2D([],[],label=name,color=hue,marker=m,mec=hue,mfc='white' if openmark else hue,
        mew=1.15 if openmark else .8,ms=5.6,lw=1.25,ls=ls)
def legend(fig,handles,center,fs=8.55,gap=1.15):
    return fig.legend(handles=handles,ncol=len(handles),loc='center',bbox_to_anchor=(center,.835),
        handlelength=1.23,columnspacing=gap,handletextpad=.35,borderaxespad=0,borderpad=0,fontsize=fs)
def categories(ax,labels):
    ax.set(ylim=(len(labels)-.5,-.5),yticks=range(len(labels)),yticklabels=labels)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
def dot(ax,x,y,col,m,ms=5.4,op=False):
    ax.plot(x,y,marker=m,ms=ms,mfc='white' if op else col,mec=col,mew=1.15 if op else .65,ls='none',zorder=4)
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
def finish(fig,n):
    fig.canvas.draw()
    r=fig.canvas.get_renderer()
    bb=fig.get_tightbbox(r)
    w,h=fig.get_size_inches()
    assert bb.x0>.002 and bb.y0>.002 and bb.x1<w-.002 and bb.y1<h-.002,(n,bb,w,h)
    for a in fig.axes:
        for label in a.texts:
            bbox=label.get_window_extent(r)
            assert a.bbox.x0-1<=bbox.x0 and bbox.x1<=a.bbox.x1+1 and a.bbox.y0-1<=bbox.y0 and bbox.y1<=a.bbox.y1+1,(n,label.get_text(),bbox,a.bbox)
    fig.savefig(out/f'fig{n}.pdf',metadata={'CreationDate':None,'Title':f'Figure {n} | Collider unfolding'})
    fig.savefig(out/f'fig{n}.svg',metadata={'Date':None})
    fig.savefig(out/f'fig{n}.png',dpi=360)
    fig.savefig(out/f'view{n}.png',dpi=130)
    plt.close(fig)
    print('Figure',n,'checked')
single=mark(ink,'o','Single',True)
full=mark(blue,'s','Full repeat')
paired=mark(blue,'s','Paired')
overlay=mark(orange,'^','Overlay')
truth=mark(teal,'o','Particle level')
reco=mark(orange,'s','Reconstructed')
# 1. New attempted-call blocks are separate from aligned old-pool splits in Fig. S7.
fig=plt.figure(figsize=(11,3.168))
a,b,c=[fig.add_axes([x,.16,w,.59]) for x,w in [(.070,.227),(.413,.222),(.780,.209)]]
for x,l,t in [(.009,'a','Fixed simulation budget'),(.345,'b','Matching the mass spectrum'),(.692,'c','Jet composition and response')]:panel(fig,x,l,t)
legend(fig,[single,paired],.156);legend(fig,[truth,reco],.502);legend(fig,[Patch(color=teal,label='Particle level'),Patch(color=orange,label='Reconstructed')],.843)
rows=D['schedule']
assert [(int(z['cut']),z['scenario']) for z in rows]==[(180,'R1'),(180,'R2'),(180,'R4'),(210,'R1'),(210,'R4')]
categories(a,[z['cut']+'  '+z['scenario'] for z in rows])
a.axhspan(2.5,4.5,color=soft,zorder=-2)
a.axvline(10.18,lw=.75,c='#9FACB5')
for i,z in enumerate(rows):
    x,y=map(float,[z['single'],z['paired']]);g=100*(1-y/x)
    check(g,float(z['gain_pct']))
    a.plot([y,x],[i,i],color='#869BAE',lw=1.55,zorder=1)
    dot(a,x,i,ink,'o',op=True);dot(a,y,i,blue,'s')
    a.text(11.03,i,f'{g:.1f}%',color=blue,weight='bold',ha='center',va='center',fontsize=8.7)
a.set(xlim=(5.9,11.88),xticks=range(6,11),xlabel='Mean interval width (GeV)')
fig.text(.265,.835,'Gain',weight='bold',color=blue,va='center',ha='center',fontsize=8.6)
categories(b,['Residual tilt','Rematched','Mass tilt'])
for i,ss in enumerate(D['shifts']):
    for (v,e),hue,m,j in zip(ss,[teal,orange],['o','s'],[-.184,.184]):
        assert e>0
        b.hlines(i+j,0,v,color=hue,lw=1.12,alpha=.50)
        b.errorbar(v,i+j,xerr=e,marker=m,ms=3.4,elinewidth=1.2,mew=1,capsize=3.6,c=hue)
        b.text(v+e+.13,i+j,f'{v:.2f}',color=hue,va='center',fontsize=8.85)
b.set(xlim=(0,5.82),xticks=range(6),xlabel='Mean mass shift (GeV)')
categories(c,['Neutral hadrons','Soft particles','Neutral mass','Outer energy','Reco. neutral share','Reco. mass',r'Missing $p_T$'])
c.axvline(0,c=ink,lw=.78);c.axhline(3.5,c=gray,ls=':',lw=.83)
for i,v in enumerate(D['components']):
    col=teal if i<4 else orange
    c.barh(i,v,color=col,height=.55,edgecolor=col,lw=.3)
    c.text(v+(.009 if v>=0 else -.009),i,f'{v:+.3f}',ha='left' if v>=0 else 'right',va='center',fontsize=8.05)
c.set(xlim=(-.135,.267),xticks=[-.1,0,.1,.2],xlabel='Mean shift / nominal SD')
a.xaxis.set_minor_locator(mpl.ticker.FixedLocator([6.5,7.5,8.5,9.5]))
finish(fig,1)

# 2. Total interval reduction, crossed decomposition and fraction retained.
def rank(v):
    v=np.array(v)
    return np.array([(v<x).sum()+.5*(v==x).sum() for x in v])
def values(data,k):
    return np.array([float(r[k]) for r in data])
fig=plt.figure(figsize=(10.45,3.46))
a,b,c,r=[fig.add_axes(z) for z in [[.064,.151,.276,.612],[.421,.151,.240,.612],[.749,.355,.238,.408],[.749,.151,.238,.204]]]
for x,l,t in [(.012,'a','Pairing and detector noise'),(.370,'b','Residual components'),(.694,'c','Resampling pileup')]:panel(fig,x,l,t)
pt=D['noise'];rho=values(pt,'rho');gain=values(pt,'gain')
assert len(pt)==75 and min(rho)>=0 and max(rho)<1.2
corr=np.corrcoef(rank(rho),rank(gain))[0,1]
assert .946<corr<.9465
sym=[('Run2','Run 2',ink,'o'),('Phase2','Phase II',purple,'v'),('calo','G4 Calo',blue,'s'),('pf','G4 PF',teal,'D')]
legend(fig,[mark(co,m,label,key=='Run2') for key,label,co,m in sym],.185,fs=8.0,gap=.74)
for key,label,co,m in sym:
    z=[row for row in pt if row['group']==key]
    a.scatter(values(z,'rho'),values(z,'gain'),s=23,marker=m,facecolor='white' if key=='Run2' else co,
        edgecolor=co if key=='Run2' else 'white',linewidth=.94 if key=='Run2' else .42,zorder=3)
u=np.linspace(0,1.2,300)
a.plot(u,100*(1-1/np.sqrt(1+u)),ls=(0,(4,2)),lw=1.3,color=gray)
a.axhline(0,c=ink,lw=.69)
a.text(.46,23.6,'Residual only',color=gray,rotation=23,fontsize=8.6)
a.text(1.16,2.0,r'$r_s = $'+f'{corr:.3f}',ha='right',fontsize=9)
a.set(xlim=(-.04,1.2),ylim=(-3,37),xticks=np.arange(0,1.21,.2),yticks=np.arange(0,36,5),
    ylabel='Interval width reduction (%)',xlabel=r'Noise-to-residual ratio  $\rho$')
a.xaxis.set_minor_locator(AutoMinorLocator(2));a.yaxis.set_minor_locator(AutoMinorLocator(2))
mom=D['moments'];assert [z['mu'] for z in mom]==['0','40','140','200']
x=np.arange(4);bottom=np.zeros(4)
spec=[('A',r'$A$',pale,ink),('VS',r'$V_S$',blue,'white'),('VB',r'$V_B$',orange,'white'),('VSB',r'$V_{SB}$',teal,'white')]
legend(fig,[Patch(color=h,label=lab) for k,lab,h,t in spec],.542,fs=9.1,gap=1.03)
for k,lab,h,col in spec:
    v=values(mom,k)
    b.bar(x,v,bottom=bottom,width=.78,color=h,edgecolor='white',lw=.55)
    for i,z in enumerate(v):
        if z>0:
            b.text(i,bottom[i]+.5*z,f'{z:.1f}',color=col,ha='center',va='center',fontsize=8.0 if z>=10 else 7.25)
    bottom+=v
check(bottom,100)
b.set(xlim=(-.54,3.54),xticks=x,xticklabels=['0','40','140','200'],xlabel=r'Mean pileup $\mu$',
    ylabel='Residual second moment (%)',ylim=(0,100),yticks=[0,25,50,75,100])
b.tick_params(axis='x',length=0);b.yaxis.set_minor_locator(AutoMinorLocator(5))
z=D['retention'];assert [k['mu'] for k in z]==['40','140','200']
w1,w2,wo=[values(z,k) for k in ('single','full','pu')]
gf=100*(1-w2/w1);go=100*(1-wo/w1);ret=100*go/gf
for checkval,k in zip((gf,go,ret),('gain_full','gain_pu','retained')):check(checkval,values(z,k))
legend(fig,[full,overlay],.865,fs=8.9,gap=1.3)
x=np.arange(3)
c.vlines(x,go,gf,lw=1.3,color='#91A3B2')
for y,col,m in [(gf,blue,'s'),(go,orange,'^')]:
    c.plot(x,y,color=col,marker=m,ms=5.7,ls="none")
    for i,v in enumerate(y):
        c.text(i,v+(1.19 if col==blue else -1.23),f'{v:.1f}',ha='center',va='bottom' if col==blue else 'top',fontsize=8.65,color=col)
c.set(xlim=(-.39,2.39),ylim=(0,22),ylabel='Reduction (%)',xticks=x,yticks=[0,5,10,15,20])
c.tick_params(axis='x',length=0,labelbottom=False)
c.yaxis.set_minor_locator(AutoMinorLocator(2))
r.set(xlim=c.get_xlim(),ylim=(0,125),yticks=[0,50,100],xticks=x,xticklabels=['40','140','200'],xlabel=r'Mean pileup $\mu$',ylabel='Retained (%)')
r.tick_params(axis='x',length=0);r.tick_params(axis='y',labelsize=8.1)
r.axhline(100,color=gray,ls='--',lw=.87,zorder=0)
r.bar(x,ret,width=.70,color='#F8DBCA',ec=orange,lw=.85)
for i,v in enumerate(ret):r.text(i,v/2,f'{v:.1f}%',ha='center',va='center',fontsize=8.15,weight='bold',color=ink)
finish(fig,2)


fig=plt.figure(figsize=(11.35,3.65))
a,b,c=[fig.add_axes([x,.161,w,.595]) for x,w in [(.055,.231),(.383,.238),(.728,.257)]]
for x,l,t0 in [(.008,'a','Jet mass at fixed call count'),(.340,'b','Migration at fixed cost'),(.687,'c','Cost of an extra overlay')]:panel(fig,x,l,t0)
legend(fig,[mark(blue,'s','Fixed fit',ls='-'),mark(ink,'D',r'Single fit, $k=1$',True)],.168,fs=8.8,gap=1.1)
z=stat('depth_precision');z=z[z.target=='mass']
a.errorbar(z.k,z.width,yerr=[z.width-z.low,z.high-z.width],color=blue,marker='s',ms=4.8,lw=1.42,capsize=3)
ctrl=stat('depth_control')
check(ctrl[ctrl.arm!='single'].width.to_numpy(),z.width.to_numpy()[:2])
t=ctrl[ctrl.arm=='single'].iloc[0]
a.errorbar([1],[t.width],yerr=[[t.width-t.low],[t.high-t.width]],color=ink,mfc='white',marker='D',ms=5.1,lw=1.25,capsize=2.7,zorder=5)
a.set(xticks=z.k,yticks=[6,7,8,9,10,11],xlim=(.05,17.2),ylim=(5.87,11.5),xlabel=r'Simulations per event $k$',ylabel=r'Width for $\langle m_J\rangle$ (GeV)')
a.yaxis.set_minor_locator(AutoMinorLocator(2))
z=stat('migration_grid')
handles=[]
for pile,hue,marker,lst in [(40,gray,'o',':'),(140,teal,'^','--'),(200,orange,'s','-')]:
 d=z[(z.mu==pile)&(z.benchmark==1)&(z.showers==1)]
 b.plot(d.overlays_per_shower,d.test,ls=lst,color=hue,lw=1.65)
 point=d.loc[d.pilot.idxmin()]
 b.plot(point.overlays_per_shower,point.test,marker=marker,color=hue,ms=6)
 handles.append(mark(hue,marker,rf'$\mu={pile}$',ls=lst))
legend(fig,handles,.500,fs=8.5,gap=.91)
b.set(xlim=(.6,16.5),ylim=(1.04,1.99),xticks=[1,2,4,6,8,12,16],yticks=np.arange(1.1,2,.2),xlabel=r'Overlays per shower $b$',ylabel=r'Projected $10^4 T$')
b.yaxis.set_minor_locator(AutoMinorLocator(2))

s=stat('migration_optimum')
v=s.loc[s.mu==200].sort_values('c')
# Minimize over ALL allowed (shower,overlay) allocations in both samples.
for row in s.itertuples():
    group=z[(z.mu==row.mu)&(z.c==row.c)]
    assert len(group)==sum(16//j for j in range(1,17))
    for column in ['pilot','test']:
        pos=group.loc[group[column].idxmin()]
        assert (pos.showers,pos.overlays_per_shower)==(getattr(row,column+'_j'),getattr(row,column+'_k'))
    check(100*(1-row.T_at_pilot/row.single),row.reduction)
assert list(v.pilot_k)==[6,3,2,1,1] and (v.pilot_j==1).all()
assert list(s.loc[s.benchmark==1].sort_values('mu').pilot_k)==[9,6,6]
x=np.arange(5)
fig.text(.853,.834,r'One shower per event, $\mu=200$',color=ink,ha='center',va='center',fontsize=9)
c.set(ylim=(0,7.1),yticks=[0,2,4,6],xlim=(-.56,4.56),xticks=x,xticklabels=['0.032','0.10','0.25','0.50','1.00'],ylabel=r'Selected overlays $b$',xlabel=r'Cost ratio $C_B/C_S$')
c.bar(x,v.pilot_k,.62,color=[orange]+['#F7D8C7']*4,edgecolor=orange,lw=1.05,zorder=2)
c.tick_params(axis='x',length=0,labelsize=8.55)
c.grid(axis='y',color='#e2e7ea',lw=.65,zorder=-1)
for j,k in enumerate(v.pilot_k):c.text(j,k+.15,str(k),ha='center',va='bottom',fontsize=9.4,fontweight='semibold')
finish(fig,3)

# Supplementary controls.
def col(p,m):
    return values([z for z in D['bounds'] if z['panel']==p and z['metric']==m],'value_GeV')
fig=plt.figure(figsize=(11.55,3.63))
c,a,b=[fig.add_axes([x,.172,w,.58]) for x,w in [(.092,.202),(.411,.225),(.767,.221)]]
for x,l,t in [(.008,'a','Upper and lower bounds'),(.342,'b','Run 2, aligned splits'),(.683,'c','$Z+$jets at pileup 200')]:panel(fig,x,l,t)
categories(c,['Jensen upper','Paired upper','Model lower'])
legend(fig,[mark(blue,'o',r'$B=0.465$'),mark(teal,'s',r'$B=0.376$',True)],.172,fs=8.95)
c.axhspan(1.5,2.5,color=soft,zorder=-3);c.axhline(1.5,c=gray,ls=':',lw=.95)
for rad,offset,co,m in [('0.465',-.175,blue,'o'),('0.376',.175,teal,'s')]:
    for i,v in enumerate(col('c','B='+rad)):
        c.hlines(i+offset,0,v,colors=co,lw=1.25,linestyles='-' if m=='o' else '--')
        dot(c,v,i+offset,co,m,op=m=='s')
        c.text(v+.29,i+offset,f'{v:.2f}',color=co,va='center',fontsize=8.8)
c.set(xlim=(0,9.52),xticks=[0,2,4,6,8],xlabel='Mass scale (GeV)')
legend(fig,[single,paired,mark(purple,'D','Split FLCI',True)],.466,8.25,.67)
fig.text(.608,.835,'Gain',va='center',ha='center',color=blue,weight='bold',fontsize=8.5)
categories(a,['R1  Closure','R2  A14','R3  Herwig','R4  Mixture','R5  Plug-in','R5  CRN'])
a.axhspan(3.5,5.5,color=soft,zorder=-3)
a.axvline(14.1,c='#9FACB5',lw=.75)
cases=['R1_Real_Closure','R2_Real_A14','R3_Real_Herwig7','R4_Real_BoostedW_BSM','R5_Real_Herwig7_JES25','R5_strict_P0_to_P_CRN']
for i,case in enumerate(cases):
    z={r['arm']:float(r['width']) for r in D['mass'] if r['case']==case}
    assert len(z)==3
    x,y,h=z['k1'],z['k2'],z['flci_split']
    a.plot([x,y],[i-.215,i+.215],color='#9EAAB3',lw=1.15,zorder=1)
    dot(a,x,i-.215,ink,'o',4.8,True);dot(a,h,i,purple,'D',4.1,True);dot(a,y,i+.215,blue,'s',4.8)
    a.text(15.43,i,f'{100*(1-y/x):.1f}%',color=blue,weight='bold',ha='center',va='center',fontsize=8.6)
a.set(xlim=(5.56,16.83),xticks=[6,8,10,12,14],xlabel='Mean interval width (GeV)')
legend(fig,[full,overlay],.848)
categories(b,[r'Mean $m_{\rm SD}$',r'Mean $m_J$',r'$m_{\rm SD}, \tau_{21}$ discr.',r'$m_J,\tau_{21}$ discr.'])
assert [z['query'] for z in D['qcd']]==['mean_mSD','mean_mass','W_2D_mSD_smooth','W_2D_smooth']
b.axhline(1.5,c=gray,ls=':',lw=.93)
for i,z in enumerate(D['qcd']):
    for key,col,m,j in [('full',blue,'s',-.185),('overlay',orange,'^',.185)]:
        v=100*(1-float(z[key])/float(z['single']))
        check(v,float(z[key+'_pct']))
        b.hlines(i+j,0,v,color=col,lw=1.65)
        dot(b,v,i+j,col,m)
        b.text(v+.73,i+j,f'{v:.1f}',color=col,va='center',fontsize=8.75)
b.set(xlim=(0,22.25),xticks=[0,5,10,15,20],xlabel='Reduction vs. single (%)')
a.xaxis.set_minor_locator(mpl.ticker.FixedLocator([7,9,11,13]))
finish(fig,'S1')

# Fig. S8. Matched track-loss stress test.
fig=plt.figure(figsize=(12.25,4.35))
A=fig.add_axes([.071,.157,.24,.675])
def stack(left):
    top=fig.add_axes([left,.323,.252,.509])
    bottom=fig.add_axes([left,.157,.252,.166],sharex=top)
    return top,bottom
B,R=stack(.398)
C,S=stack(.733)
def title(ax,t,desc):
    x=ax.get_position().x0
    fig.text(x,.932,t,fontsize=12.3,fontweight='bold')
    fig.text(x,.866,desc,color=sub,fontsize=10.6)
sub=gray
title(A,'(a)  Width reduction retained','200 paired refits per setting')
A.set_xlim(-.48,2.48);A.set_ylim(49,126)
A.set_xticks([0,1,2],['Baseline','Moderate','Extreme'],fontsize=9)
A.tick_params(axis='x',length=0,pad=5);A.set_ylabel('Reduction retained (%)',fontsize=10.5)
A.set_yticks([50,60,70,80,90,100,110,120]);A.yaxis.set_minor_locator(AutoMinorLocator(2))
A.axhline(100,color=gray,lw=1,ls='--')
y=read('cluster_summary.csv')
for j in range(3):
    origin,=[a for a in y if a['model']==str(j) and a['design']=='partition']
    boot,=[a for a in y if a['model']==str(j) and a['design']=='refit']
    m=float(origin['retention'])*100
    low=float(boot['ratio_0.025'])*100;high=float(boot['ratio_0.975'])*100
    A.errorbar(j,m,yerr=[[m-low],[high-m]],color=teal,fmt='o',ms=6,capsize=5,lw=1.7)
    A.text(j,high+2.6,f'{m:.1f}%',color=teal,ha='center',fontsize=10.2,weight='bold')
A.text(1,53.3,'Central 95% of individual refit ratios',va='bottom',ha='center',fontsize=8.1,color=gray)
sub=gray
title(B,'(b)  Fixed simulation count',r'24,000 simulations, $\mu=200$')
title(C,'(c)  Equal estimated cost',r'55 core-hours, $\mu=200$')
z=read('widths.csv');q=read('corrected_widths.csv')
lab=['Baseline','Moderate','Extreme']

def arm(m,t):
    v=[r for r in (q if t=='equal' else z) if r['model']==str(m) and r['obs']=='mean_mSD' and (t=='equal' or (r['target']==r['model'] and r['method']==t))]
    assert [int(r['trial']) for r in v]==list(range(20))
    return np.array([float(r['width']) for r in v])

full=('full_12k','Full',blue,'s')
def compare(ax,r,data,off):
    handles=[];ticks=np.arange(3);means=[]
    for j,(t,name,hue,mrk) in enumerate(data):
        vals=np.array([arm(i,t) for i in range(3)])
        means.append(vals.mean(axis=1))
        h=ax.errorbar(ticks+off[j],means[-1],yerr=vals.std(axis=1,ddof=1),label=name,color=hue,capsize=3,
                    elinewidth=1.35,marker=mrk,ms=6.2,markeredgecolor=hue,mfc='white' if t=='k1_24k' else hue,
                    markeredgewidth=1.05,linestyle='none')
        handles.append(h)
    ax.set_xlim(-.5,2.5)
    ax.tick_params(labelbottom=False,axis='x',top=False,bottom=False)
    ax.set_ylabel('Mean width (GeV)',fontsize=10.5)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(handles=handles,loc='upper left',ncol=len(data),frameon=False,fontsize=10.3,handlelength=1.25,
              handletextpad=.15,columnspacing=.8,borderaxespad=.65,borderpad=0)
    r.set_xticks(ticks,lab,fontsize=9)
    r.tick_params(axis='x',pad=6,top=False,bottom=False)
    r.set_ylim(.940,1.065);r.set_yticks([.96,1.,1.04],['0.96','1.00','1.04'],fontsize=9.2)
    r.axhline(1,ls='--',color=sub,lw=.9)
    r.set_ylabel('Overlay\n/ Full',rotation=90,fontsize=9.4,labelpad=3)
    ratios=means[-1]/means[-2]
    r.plot(ticks,ratios,marker='^',ms=6,color=orange,ls='none')
    for i,a in enumerate(ratios):
        r.text(i,1.049 if a>1 else .956,f'{a:.3f}',color=orange,va='center',ha='center',fontsize=9.6)
    print('means',means,'overlay/full',ratios)
compare(B,R,[('k1_24k','Single',ink,'o'),full,('pu_12k','Overlay',orange,'^')],[-.17,0,.17])
compare(C,S,[full,('equal','Overlay',orange,'^')],[-.10,.10])
B.set(ylim=(11.65,17.34),yticks=[12,13,14,15,16,17])
C.set(ylim=(11.74,14.06),yticks=[12,12.5,13,13.5,14])
finish(fig,'S3')

# Fig. 4. Quota-matched truth distributions, margin pairs and exact binomial intervals.
from scipy.stats import beta, binomtest
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import matplotlib.patheffects as pe
maps=json.loads((root/'maps.json').read_bytes())
counts={k:np.array(v,dtype='int64') for k,v in maps['counts'].items()}
m=np.array(maps['mass_edges_GeV']);t=np.array(maps['tau21_edges'])
N=maps['events_per_target']
assert N==32*12000 and np.allclose(np.diff(m),5) and np.allclose(np.diff(t),.05)
with (root.parents[3]/'confirmation/records/w/rows.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f));checks=read('map_checks.csv')
assert len(rows)==192 and len(checks)==128
for key,v in counts.items():
    blocks=[u for u in checks if u['level']+'_'+u['hypothesis']==key]
    assert len(blocks)==32 and sum(int(x['events']) for x in blocks)==N and v.sum()==sum(int(x['visible']) for x in blocks)
    assert all(int(u['visible'])+int(u['outside'])==12000 for u in blocks)
    for u in blocks:
        ids=[x for x in rows if x['trial']==u['trial'] and x['hypothesis']==u['hypothesis']]
        assert len(ids)==3
        for x in ids:
            assert (x['q_train'],x['q_eval'])==(u['q_train'],u['q_eval'])
            if key.startswith('particle'):check(float(u['score_mean']),float(x['truth']))
def zvals(h,k,field):
    z=sorted((u for u in rows if u['method']==k and u['hypothesis']==h),key=lambda u:int(u['trial']))
    assert [int(u['trial']) for u in z]==list(range(100,132))
    return values(z,field)
def margins(h,k):
    d=zvals(h,k,'lo')-zvals(h,k,'refhi')
    check(d,zvals(h,k,'margin'))
    assert np.all(zvals(h,k,'hi')>=zvals(h,k,'reflo'))
    check((d>0).astype(int),zvals(h,k,'excluded'))
    return 100*d
summary=read('summary.csv')
def cp(h,k):
    n=int((margins(h,k)>0).sum())
    y=[n/32,beta.ppf(.025,n,33-n) if n else 0.,beta.ppf(.975,n+1,32-n) if n<32 else 1.]
    a,=[v for v in summary if v['hypothesis']==h and v['method']==k]
    check(y,[float(a[v]) for v in ('rate','cp_low','cp_high')])
    return n,100*np.array(y)
x=margins('injected','k1');y=margins('injected','k2')
k=(x<=0)&(y>0);both=(x>0)&(y>0);neither=(x<=0)&(y<=0)
assert (k.sum(),both.sum(),neither.sum())==(14,17,1)
check(binomtest(14,14).pvalue,0.0001220703125)
dl=(y-x).mean();dw=100*(zvals('injected','k2','width')-zvals('injected','k1','width')).mean()
dc=100*(zvals('injected','k2','midpoint_error')-zvals('injected','k1','midpoint_error')).mean()
check(dl,dc-dw*.5)
print('Change in lower margin, center and width (pp):',dl,dc,dw)
cmap=LinearSegmentedColormap.from_list('signed',['#144E87','#337CA8','#86BBCE','#F9FAF7','#F6BA76','#CC5718','#8E241E'],N=257)
def heat(ax,layer,absolute=None):
    if absolute:
        V=counts[layer+'_'+absolute]*100/N
        im=ax.pcolormesh(m,t,V.T,cmap='cividis',norm=LogNorm(vmin=100/N,vmax=7),edgecolors='face',linewidth=.07,antialiased=False)
    else:
        V=(counts[layer+'_injected']-counts[layer+'_null'])*100/N
        assert np.max(np.abs(V))<.70
        im=ax.pcolormesh(m,t,V.T,cmap=cmap,vmin=-.70,vmax=.70,edgecolors='face',linewidth=.07,antialiased=False)
    ax.set(xticks=[0,40,80,120,160],yticks=[0,.2,.4,.6,.8,1],xlabel=r'Soft Drop mass $m_{\rm SD}$ (GeV)',ylabel=r'$\tau_{21}$',xlim=(0,160),ylim=(0,1))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2));ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    M,T=np.meshgrid(np.linspace(0,160,601),np.linspace(0,1,501))
    H=np.exp(-.5*((M-76.)/14.)**2)/(1+np.exp((T-.55)/.08))
    if layer=='particle':
        cs=ax.contour(M,T,H,levels=[.5],colors=ink,linestyles='--',linewidths=1.1)
        cs.set_path_effects([pe.Stroke(linewidth=2.45,foreground='white'),pe.Normal()])
    return im
def scale(fig,im,left,base,high,log=False):
    a=fig.add_axes([left,base,.010,high]);cbar=fig.colorbar(im,cax=a)
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_rasterized(False)
    if log:
        cbar.set_ticks([.001,.01,.1,1.]);cbar.set_ticklabels(['0.001','0.01','0.1','1'])
    else:
        cbar.set_ticks([-.6,-.3,0,.3,.6]);cbar.set_ticklabels(['−0.6','−0.3','0','0.3','0.6'])
    a.tick_params(labelsize=8.5,right=True,left=False,direction='out',length=2.2,pad=2.3)
    cbar.minorticks_off()

fig=plt.figure(figsize=(11.5,3.91))
lo=.154;h=.605
a,b,c=[fig.add_axes([xpos,lo,w,h]) for xpos,w in [(.047,.217),(.402,.251),(.742,.244)]]
for left,tag,name in [(.009,'a',r'Particle-level $W$ decays'),(.353,'b',r'$Z+$jets background exclusion'),(.702,'c',r'Precision of $\langle h_W\rangle$')]:
    panel(fig,left,tag,name)
fig.text(.169,.838,r'15% $WZ$ injection $-$ background (pp/bin)',ha='center',va='center',fontsize=8.65)
im=heat(a,'particle');scale(fig,im,.273,lo,h)
a.annotate(r'$h_W=0.5$',xy=(86.5,.496),xytext=(118,.687),ha='center',va='center',fontsize=8.8,arrowprops=dict(arrowstyle='->',color=ink,lw=.85))
d=stat('fractions')
d=d[d.phase!='nested0']
handles=[]
for key,hue,marker,lst,txt,op,zo in [('k1',ink,'o','--','Single',True,5),('k2',blue,'s','-','Paired',False,6),('split_flci',purple,'^',':','Split FLCI',True,4)]:
 u=d[d.method==key].sort_values('pct')
 handles.append(mark(hue,marker,txt,op,lst))
 v=u[u.pct.between(12.5,17.5)]
 if key!='split_flci':b.fill_between(v.pct.to_numpy(),v.cp_low.to_numpy(),v.cp_high.to_numpy(),color=hue,alpha=.088,lw=0)
 b.plot(v.pct,v.pct_up,lw=1.38,color=hue,ls=lst,marker=marker,ms=4.4,mfc='white' if op else hue,mew=1,zorder=zo)
 v=u[u.phase=='main']
 c.plot(v.pct,v.rmse,color=hue,ls=lst,marker=marker,ms=5.1,mfc='white' if op else hue,lw=1.48,mew=1,zorder=zo)
for xc in [.519,.854]:legend(fig,handles,xc,fs=8.5,gap=.87)
b.set(ylim=(-6,106),xlim=(12.27,17.73),xticks=[12.5,13.5,14.5,15.5,16.5,17.5],yticks=[0,20,40,60,80,100],xlabel=r'Injected $WZ$ event fraction (%)',ylabel='Exclusion rate (%)')
c.set(xlim=(-.8,20.8),ylim=(0,2.57),xticks=[0,5,10,15,20],yticks=[0,.5,1,1.5,2,2.5],xlabel=r'Injected $WZ$ event fraction (%)',ylabel='Midpoint RMSE (pp)')
for ax in (b,c):ax.yaxis.set_minor_locator(AutoMinorLocator(2));ax.xaxis.set_minor_locator(AutoMinorLocator(2))
finish(fig,4)
fig=plt.figure(figsize=(11.5,3.91))
b,a,c=[fig.add_axes([xpos,lo,wid,h]) for xpos,wid in [(.063,.241),(.397,.242),(.743,.242)]]
for left,tag,name in [(.009,'a','Confidence interval limits'),(.343,'b',r'$W$-jet discriminant variations'),(.699,'c','High-pileup sensitivity')]:
 panel(fig,left,tag,name)
fig.text(.177,.836,r'210 GeV, McNemar $p=1.22\times10^{-4}$',ha='center',va='center',fontsize=9)
b.set(xlim=(-.65,.65),ylim=(-.33,1.30),xticks=[-.6,-.3,0,.3,.6],yticks=[-.25,0,.25,.5,.75,1.0,1.25],xlabel=r'$\Delta_{\rm single}$ (percentage points)',ylabel=r'$\Delta_{\rm paired}$ (pp)')
b.fill_between([-.65,0],0,1.30,color='#DBF0E9',zorder=-5)
b.axhline(0,color=ink,lw=.90);b.axvline(0,color=ink,lw=.90)
b.plot([-.33,.65],[-.33,.65],ls='--',lw=.9,color=gray)
b.xaxis.set_minor_locator(AutoMinorLocator(3));b.yaxis.set_minor_locator(AutoMinorLocator(2))
for ind,co,mar in [(k,teal,'s'),(both,blue,'o'),(neither,'white','o')]:
    b.scatter(x[ind],y[ind],s=26,marker=mar,facecolor=co,edgecolors=ink if co=='white' else 'white',lw=1.2 if co=='white' else .55,zorder=5)
b.text(-.603,1.161,'14 paired only',color=teal,fontsize=8.4,weight='bold')
b.text(.067,1.161,'17 both',color=blue,fontsize=8.4,weight='bold')
b.text(.595,-.218,'1 neither',ha='right',fontsize=8.3)

z=stat('grid_contrasts')
a.plot([.4,2.65],[.4,2.65],'--',color=gray,lw=1)
for val,hue,mk in [(10,orange,'^'),(14,blue,'s'),(18,teal,'o')]:
 d=z[z.sigma==val];a.scatter(d.rmse_k1,d.rmse_k2,color=hue,marker=mk,s=15,linewidths=.25)
a.set(xlim=(.4,2.65),ylim=(.4,2.65),yticks=[.5,1,1.5,2,2.5],xticks=[.5,1,1.5,2,2.5],xlabel='Single RMSE (percentage points)',ylabel='Paired RMSE (pp)')
legend(fig,[mark(orange,'^',r'$\sigma_m=10$ GeV'),mark(blue,'s','14 GeV'),mark(teal,'o','18 GeV')],.516,fs=8.7,gap=.8)
z=stat('pileup')
handles=[]
for ky,hue,mk,ls,tt in [('k1_24k',ink,'o',':','Single'),('full_12k',blue,'s','-','Full repeat'),('pu_12k',orange,'^','--','Overlay')]:
 d=z[(z.mu==200)&(z.obs=='mean_mSD')&(z.method==ky)]
 c.plot(d.pct,d.up,color=hue,marker=mk,mfc='white' if ky=='k1_24k' else hue,ms=5,ls=ls,lw=1.5)
 handles.append(mark(hue,mk,tt,ky=='k1_24k',ls))
legend(fig,handles,.854,fs=8.5,gap=.8)
c.set(ylim=(-6,106),xlim=(-1,31),xticks=[0,5,10,15,20,25,30],yticks=[0,20,40,60,80,100],xlabel=r'Injected $WZ$ event fraction (%)',ylabel='Exclusions per 100 splits')
for ax in (a,c):ax.yaxis.set_minor_locator(AutoMinorLocator(2));ax.xaxis.set_minor_locator(AutoMinorLocator(2))
finish(fig,5)

fig=plt.figure(figsize=(11.5,3.54))
for j,(left,level,hyp,ttl,subt) in enumerate([(.052,'particle','null','$Z+$jets','Particle level (% per bin)'),(.389,'particle','injected',r'15% $WZ$ injection','Particle level (% per bin)'),(.726,'reco',None,'After reconstruction',r'Injection $-$ background (pp per bin)')]):
    panel(fig,left-.039,'abc'[j],ttl)
    fig.text(left+.105,.838,subt,ha='center',va='center',fontsize=9.3)
    ax=fig.add_axes([left,.159,.212,.584])
    im=heat(ax,level,hyp)
    scale(fig,im,left+.219,.159,.584,hyp!=None)
finish(fig,'S4')

q=pd.read_csv(root/'full_scale_trial0.csv')
fig=plt.figure(figsize=(11.7,3.73))
for i,x0 in enumerate([.059,.56]):
 a=fig.add_axes([x0,.214,.423,.53]);panel(fig,x0-.048,'ab'[i],['Particle-level jet mass','Ratio to the injected spectrum'][i])
 y=np.arange(10)
 scale=100 if i==0 else 1/q.r4.values
 for j,(lo,hi) in enumerate(zip(q.paired_kl_lo*scale,q.paired_kl_hi*scale)):
  a.fill_between([j-.465,j+.465],[lo]*2,[hi]*2,facecolor='#dfebf6',edgecolor='#94b9d9',lw=.7)
 for nm,col,mk,off,tag in [('r1',ink,'o',-.3,r'$Z+$jets'),('r4',orange,'s',-.15,r'15% $WZ$'),('paired',blue,'D',0,'Paired fit'),('of',purple,'^',.15,'OmniFold'),('ibu',teal,'v',.30,'IBU')]:
  v=q[nm].to_numpy()*scale
  er=None if nm not in ['of','ibu'] else [v-q[nm+'_lo'].values*scale,q[nm+'_hi'].values*scale-v]
  a.errorbar(y+off,v,yerr=er,label=tag,color=col,ms=4.35,marker=mk,mfc='white' if nm=='r1' else col,ls='none',capsize=1.7,lw=1)
 a.set_xlim(-.55,9.55);a.set_xticks(y,q.bin.to_list(),rotation=28,fontsize=7.9)
 a.set_ylim(0,1.075*max(q.paired_kl_hi*scale));a.set_ylabel(['Events per bin (%)','Ratio'][i]);a.set_xlabel(r'Jet mass bin (GeV)')
 if i:a.axhline(1,c=gray,lw=.8,zorder=0,ls='--')
 hh,_=a.get_legend_handles_labels()
legend(fig,[Patch(label='Paired interval',fc='#dfebf6',ec='#94b9d9')]+hh,.5,fs=9.4,gap=1.45)
finish(fig,'S2')
