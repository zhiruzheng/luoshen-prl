"""Draw the Letter's 12 panels from the archived numerical tables.

Usage: python letter_figures.py REPOSITORY OUTPUT
A copy of the extracted plot inputs is written alongside the PDF and SVG files.
To use a standalone copy, replace REPOSITORY by the path to plot_data.json.
"""
from pathlib import Path
import csv,json,math,sys,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
if not __debug__:raise RuntimeError("Do not disable validation with -O.")
root,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
def source(base):
    inputs={}
    def take(rel):
        b=(base/rel).read_bytes()
        inputs[rel]=hashlib.sha256(b).hexdigest()
        return b.decode('utf-8-sig')
    def csvrows(rel):
        return list(csv.DictReader(take(rel).splitlines()))
    def data(name):
        return json.loads(take('results/real_cpp_'+name+'.json'))
    ev='verification/evidence/'
    ex='revision/expected/'
    sched=csvrows(ev+'08/attempt_summary.csv')
    p=csvrows(ev+'08/projection.csv')
    shifts=[]
    for mode,suffix in [('residual',''),('residual','_matched'),('mass_control','')]:
        row,=[u for u in p if (u['tilt'],u['mode'],u['grid'],u['fold'])==('bootstrap',mode,'mass_1','all')]
        shifts.append([[float(row[k+suffix+e]) for e in ['','_se']] for k in ['truth','reco']])
    t=data('witness_truth_genparticle_autopsy')['witnesses']['B_0.465']['truth_GenParticle_14']
    h=data('step1_autopsy_and_obs_k2')['part1a_witness_autopsy']['B_0.465']['reco_15D_indep_seed_Y2_shifts']
    components=[z[k]['delta_in_sd'] for z,ks in [(t,['n_nhad_gen','n_soft2_gen','m_neut_gen','f_outer05_gen']),(h,['f_E_nhad','Mass','MET_mag'])] for k in ks]
    pt=csvrows(ev+'07/Figure2_points.csv')
    moment=csvrows(ev+'07/Fig2_moments.csv')
    gain=csvrows(ev+'07/Fig2_retention.csv')
    bounds=csvrows(ev+'08/figure3.csv')
    mass=csvrows(ex+'mass_centers.csv')
    qcd=[x for x in csvrows(ex+'qcd_widths.csv') if x['mu']=='200']
    resp=csvrows(ex+'response_widths.csv')
    attempt=[r for r in mass if r['protocol']=='attempts']
    for r in sched:
        z={row['arm']:row for row in attempt if row['case']==r['cut']+' '+r['scenario']}
        for k in ('single','paired'):
            assert int(r['n'])==int(z[k]['n'])==20
            assert math.isclose(float(r[k]),float(z[k]['width']),abs_tol=1.e-8)
    return dict(sources=inputs,schedule=sched,shifts=shifts,components=components,
        noise=pt,moments=moment,retention=gain,bounds=bounds,
        mass=[r for r in mass if r['protocol']=='aligned'],qcd=qcd,response=resp)
D=source(root) if root.is_dir() else json.loads(root.read_text(encoding='utf8'))
(out/'plot_data.json').write_bytes((json.dumps(D,indent=2,sort_keys=True)+'\n').encode())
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
full=mark(blue,'s','Full pair')
paired=mark(blue,'s','Paired')
overlay=mark(orange,'^','Overlay')
truth=mark(teal,'o','Particle level')
reco=mark(orange,'s','Reconstructed')
# 1. New attempted-call blocks are separate from aligned old-pool splits in Fig. 4.
fig=plt.figure(figsize=(11,3.168))
a,b,c=[fig.add_axes([x,.16,w,.59]) for x,w in [(.070,.227),(.413,.222),(.780,.209)]]
for x,l,t in [(.009,'a','Equal detector attempts'),(.345,'b','Matching the mass spectrum'),(.692,'c','Particle content and readout')]:panel(fig,x,l,t)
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
# 3. Predictors are categorical. The last row is a separate Gaussian experiment.
fig=plt.figure(figsize=(10.45,3.46))
a,b,c=[fig.add_axes([x,.197,w,.567]) for x,w in [(.061,.250),(.389,.247),(.766,.22)]]
for x,l,t in [(.014,'a','Choice of predictor'),(.353,'b','Reconstructed inputs'),(.698,'c','Upper and lower bounds')]:panel(fig,x,l,t)
rows=D['bounds'];assert len(rows)==16
def col(p,m):
    return values([z for z in rows if z['panel']==p and z['metric']==m],'value_GeV')
y=col('a','residual_sd')
fig.text(.186,.835,'23,999 evaluation pairs',va='center',ha='center',fontsize=8.7)
x=np.arange(4)
a.set(xlim=(-.5,3.5),ylim=(5.8,6.65),xticks=x,xticklabels=['1D\nspline','6D\nadditive','6D\nRBF','6D\ntrees'],
      yticks=np.arange(5.8,6.61,.2),ylabel='Residual SD (GeV)')
a.tick_params(axis='x',length=0,pad=4)
a.yaxis.set_minor_locator(AutoMinorLocator(2))
a.plot(x,y,'o',color=blue,ms=6.35)
for i,v in enumerate(y):
    a.text(i,v+.055,f'{v:.2f}',color=blue,ha='center',fontsize=9.2)
x=np.arange(3)
legend(fig,[mark(blue,'o','Residual SD',ls='-'),mark(teal,'s','Mass gap',True,'--')],.513,fs=8.6)
for met,co,m,offset,ls in [('sd_hepmc_GeV',blue,'o',.17,'-'),('witness_B_gap_B0465_GeV',teal,'s',-.20,'--')]:
    v=col('b',met)
    b.plot(x,v,color=co,marker=m,ls=ls,lw=1.4,ms=5.45,mfc=co if co==blue else 'white',mew=1.2)
    for i,z in enumerate(v):
        b.text(i,z+offset,f'{z:.2f}',color=co,ha='center',va='bottom' if offset>0 else 'top',fontsize=9.1)
b.set(xlim=(-.4,2.4),ylim=(3.25,6.73),xticks=x,xticklabels=['6D\nbase','10D\n+ cal., MET','15D\n+ tracks, PF'],yticks=np.arange(3.5,6.6,.5),ylabel='Mass scale (GeV)')
b.tick_params(axis='x',length=0,pad=4);b.yaxis.set_minor_locator(AutoMinorLocator(2))
categories(c,['Jensen upper','Paired upper','Model lower'])
legend(fig,[mark(blue,'o',r'$B=0.465$'),mark(teal,'s',r'$B=0.376$',True)],.851,fs=8.95)
c.axhspan(1.5,2.5,color=soft,zorder=-3);c.axhline(1.5,c=gray,ls=':',lw=.95)
for rad,offset,co,m in [('0.465',-.175,blue,'o'),('0.376',.175,teal,'s')]:
    for i,v in enumerate(col('c','B='+rad)):
        c.hlines(i+offset,0,v,colors=co,lw=1.25,linestyles='-' if m=='o' else '--')
        dot(c,v,i+offset,co,m,op=m=='s')
        c.text(v+.29,i+offset,f'{v:.2f}',color=co,va='center',fontsize=8.8)
c.set(xlim=(0,9.52),xticks=[0,2,4,6,8],xlabel='Mass scale (GeV)')
finish(fig,3)

# 4. Matched original-pool comparisons and separate detector assumptions.
fig=plt.figure(figsize=(11.1,3.22))
a,b,c=[fig.add_axes([x,.167,w,.605]) for x,w in [(.083,.234),(.427,.220),(.758,.230)]]
for x,l,t in [(.012,'a','Run 2, aligned splits'),(.346,'b','QCD at pileup 200'),(.681,'c','Response at pileup 200')]:panel(fig,x,l,t)
legend(fig,[single,paired,mark(purple,'D','Split FLCI',True)],.146,8.25,.67)
fig.text(.285,.835,'Gain',va='center',ha='center',color=blue,weight='bold',fontsize=8.5)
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
legend(fig,[full,overlay],.523)
categories(b,[r'Mean $m_{\rm SD}$',r'Mean $m_J$',r'$m_{\rm SD}, \tau_{21}$ score',r'$m_J,\tau_{21}$ score'])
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
categories(c,['PF, broad','PF, two scales','Calo, broad','Calo, two scales'])
legend(fig,[single,full],.852)
c.axhspan(1.5,3.5,color=soft,zorder=-3)
assert [(z['view'],z['mode']) for z in D['response']]==[(v,t) for v in ('pf','calo') for t in ('transport','templates')]
for i,z in enumerate(D['response']):
    x,y=float(z['single']),float(z['full'])
    check(100*(1-y/x),float(z['gain_pct']))
    c.plot([x,y],[i-.157,i+.157],color='#97A6B3',lw=1.3)
    dot(c,x,i-.157,ink,'o',5.1,True);dot(c,y,i+.157,blue,'s',5.1)
    c.text(x-.53,i-.157,f'{x:.2f}',color=ink,ha='right',va='center',fontsize=8.55)
    c.text(y+.53,i+.157,f'{y:.2f}',color=blue,ha='left',va='center',fontsize=8.55)
c.set(xlim=(11,26.43),xticks=[12,15,18,21,24],xlabel=r'Width for mean $m_{\rm SD}$ (GeV)')
a.xaxis.set_minor_locator(mpl.ticker.FixedLocator([7,9,11,13]))
finish(fig,4)
