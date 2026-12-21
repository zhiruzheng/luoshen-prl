"""Generate the three-panel appendix figure from the verified trial endpoints."""
import csv,math,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
P=Path(__file__).resolve().parent
D=P/'detector/evidence/06/native/tier_8'
def rows(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
from matplotlib.ticker import AutoMinorLocator
ink='#191F26';sub='#394651';teal='#007563';orange='#BD4A08';blue='#195EAB'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.7,'axes.labelcolor':ink,
   'axes.edgecolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.direction':'in','ytick.direction':'in',
   'xtick.top':True,'ytick.right':True,'xtick.major.size':4,'ytick.major.size':4,'axes.linewidth':.85,
   'mathtext.fontset':'dejavusans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'LuoshenS8'})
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
title(A,r'(a)  $W$ sensitivity',r'S7, 210 GeV, 15% $ZW$')
title(B,'(b)  Fixed readouts',r'24,000 readouts, $\mu=200$')
title(C,'(c)  Equal estimated cost',r'55 core-hours, $\mu=200$')
x=rows(P/'w/rows.csv')
def v(a):
    return np.array([100*float(r['margin']) for r in x if r['hypothesis']=='injected' and r['method']==a])
single,paired=v('k1'),v('k2')
assert single.size==paired.size==32
assert all([int(r['trial']) for r in x if r['hypothesis']=='injected' and r['method']==a]==list(range(100,132)) for a in ('k1','k2'))
A.set(xlim=(-.65,.62),ylim=(-.31,1.22),xticks=[-.6,-.3,0,.3,.6],yticks=[-.25,0,.25,.50,.75,1.])
A.fill_between([-.65,0],0,1.22,color='#DEF1EA',zorder=-5)
A.axhline(0,color=ink,linewidth=.8);A.axvline(0,color=ink,linewidth=.8)
A.plot([-.3,.62],[-.3,.62],ls='--',lw=.8,color='#768391')
k=(single<=0)&(paired>0)
both=(single>0)&(paired>0)
assert k.sum()==14 and both.sum()==17 and not ((single>0)&(paired<=0)).any()
A.scatter(single[both],paired[both],color=blue,edgecolors='white',s=34,lw=.7,zorder=4)
A.scatter(single[~(k|both)],paired[~(k|both)],facecolors='white',edgecolor=ink,s=32,lw=1.2,zorder=4)
A.scatter(single[k],paired[k],color=teal,edgecolors='white',s=32,lw=.7,marker='s',zorder=4)
A.text(-.60,1.113,str(int(k.sum()))+' paired only',fontsize=9.8,color=teal,weight='bold')
A.text(.035,1.113,str(int(sum((single>0)&(paired>0))))+' both',fontsize=10,color=blue,weight='bold')
A.set_xlabel('Single lower margin (pp)');A.set_ylabel('Paired lower margin (pp)')
A.text(.55,-.245,'1 neither',ha='right',fontsize=10)
A.xaxis.set_minor_locator(AutoMinorLocator(3))
A.yaxis.set_minor_locator(AutoMinorLocator(2))
z=rows(D/'widths.csv');q=rows(D/'corrected_widths.csv')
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
    ax.set_ylabel('Mean width (GeV)')
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(handles=handles,loc='upper left',ncol=len(data),frameon=False,fontsize=10.3,handlelength=1.25,
              handletextpad=.15,columnspacing=.8,borderaxespad=.65,borderpad=0)
    r.set_xticks(ticks,lab,fontsize=10.2)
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
fig.canvas.draw()
box=fig.get_tightbbox(fig.canvas.get_renderer())
assert box.x0>=0 and box.y0>=0 and box.x1<12.25 and box.y1<4.35,box
for ext in ['png','svg','pdf']:
    meta={'CreationDate':None} if ext=='pdf' else ({'Date':None} if ext=='svg' else {})
    fig.savefig(P/('summary.'+ext),dpi=360,metadata=meta)
fig.savefig(P/'preview.png',dpi=110)

