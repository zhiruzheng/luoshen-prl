"""Signed lower margins for the three designs on aligned targets."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
from report import read,R
def main(out):
    palette=['#1d688c','#bd4f20','#00786b']
    ink='#172e43'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.7,'text.color':ink,'axes.edgecolor':ink,
        'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.spines.left':False,'axes.spines.top':False,
        'axes.spines.right':False,'xtick.major.size':3,'ytick.major.size':0,'axes.axisbelow':True})
    fig,ax=plt.subplots(2,2,figsize=(10.1,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.185,right=.982,top=.846,bottom=.128,wspace=.123,hspace=.30)
    data=read(R/'matched_rows.csv')+read(R/'power_rows.csv')
    v=[float(x['margin'])*100 for x in data if x['hypothesis']=='injected']
    l,h=np.floor(min(v)*2-.3)/2,np.ceil(max(v)*2+.3)/2
    for i,study in enumerate(('matched','power')):
        for j,score in enumerate(('7','10')):
            p=ax[i,j]
            p.set_xlim(l,h);p.set_ylim(5.72,-.63)
            p.axvspan(0,h,color='#ebf5f2',zorder=-6)
            p.axvline(0,color='#304052',lw=.95,linestyle='--',zorder=-1)
            p.axhline(2.5,color='#aebfc7',lw=.75,zorder=-3)
            p.grid(axis='x',color='#d6e0e9',lw=.45)
            label=('Matched targets','New pseudo-data')[i]+('   /   S7','   /   S10')[j]
            p.set_title('('+chr(97+i*2+j)+')   '+label,loc='left',fontweight='bold',fontsize=10,pad=7)
            if j==0:p.set_yticks(np.arange(6),['Single','Paired','Split FLCI']*2)
            for k,cut in enumerate(('180','210')):
                if j==0:p.text(-.284,k*3+1.,cut+' GeV',ha='center',va='center',transform=p.get_yaxis_transform(),rotation=90,fontsize=9,fontweight='bold')
                for a,method in enumerate(('k1','k2','split_flci')):
                    t=3*k+a
                    w=[q for q in data if (q['study'],q['score'],q['cut'],q['method'],q['hypothesis'])==(study,score,cut,method,'injected')]
                    assert len(w)==20 and sorted(int(y['trial']) for y in w)==list(range(20))
                    vals=np.array([100*float(y['margin']) for y in w])
                    off=np.tile([-.12,.11,-.20,.19,.0],4)
                    p.scatter(vals,t+off,s=13,alpha=.60,edgecolors='none',color=palette[a])
                    p.scatter(vals.mean(),t,s=39,marker='D',linewidths=.7,facecolors=ink,edgecolors='white',zorder=4)
            if i:p.set_xlabel('Lower margin (percentage points)')
    fig.text(.02,.953,'15% ZW injection',fontsize=12,fontweight='bold')
    fig.text(.31,.953,'Each dot is one trial. Diamonds show means over 20 trials.',fontsize=9.5)
    fig.text(.981,.953,'Shading marks positive margins',fontsize=9.3,color='#00786b',ha='right')
    fig.canvas.draw()
    box=fig.get_tightbbox(fig.canvas.get_renderer())
    assert box.x0>=0 and box.y0>=0 and box.x1<10.1 and box.y1<5.5,box
    fig.savefig(out,dpi=300)
    plt.close(fig)
if __name__=='__main__':main(Path(sys.argv[1]))
