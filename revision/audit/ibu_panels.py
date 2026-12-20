"""Render the IBU panels and validate retained gains from archived numerical inputs."""
import sys,csv,gzip,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ibu_transfer import write

def read(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def budget_test(inp,out):
    ref=read(inp/'S19_factors.csv')
    h=read(inp/'S19_history_intervals.csv.gz')
    keys=['k1_24k','full_12k','pu_12k','pu_eqtot']
    estimates={}
    for r in h:
        if r['reg']=='r1' and r['method'] in keys:
            i=(r['det'],int(r['mu']),r['obs'],r['method'])
            q=estimates.setdefault(i,{})
            assert int(r['trial']) not in q
            q[int(r['trial'])]=float(r['hi'])-float(r['lo'])
    assert len(estimates)==96 and all(len(x)==100 for x in estimates.values())
    led=[]
    for mu in (40,140,200):
        for det in ('pf','calo'):
            for hname in ('mean_mSD','mean_mass','W_2D_mSD_smooth','W_2D_smooth'):
                widths={k:st.mean(estimates[det,mu,hname,k].values()) for k in keys}
                s,f,o,c=widths.values()
                z={r['method']:r for r in ref if r['reg']=='r1' and r['obs']==hname and r['det']==det and int(r['mu'])==mu}
                for k in keys:assert abs(float(z[k]['A_w'])-widths[k])<1e-7
                row=dict(mu=mu,view=det,query=hname,**widths,
                         retained_pct=100*(s-o)/(s-f),full_gain_pct=100*(1-f/s),overlay_gain_pct=100*(1-o/s))
                for code in 'ABCD':
                    b,t=(float(z[k][code+'_w']) for k in ('full_12k','pu_eqtot'))
                    row[code+'_full']=b
                    row[code+'_overlay_eqcost']=t
                    row[code+'_change_pct']=100*(t/b-1)
                led.append(row)
    for code in 'ABCD':
        assert [sum(q[code+'_change_pct']<0 for q in led if q['mu']==mu) for mu in (40,140,200)]==[0,3,6]
    write(out/'s19_comparison.csv',led)

def draw(exp,out):
    rows=read(exp/'comparisons.csv')
    ink='#182e43';palette={'pf':'#00776e','calo':'#245b99'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.1,'axes.labelcolor':ink,'text.color':ink,
      'axes.edgecolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.color':ink,
      'ytick.color':ink,'legend.frameon':False,'axes.axisbelow':True,'xtick.major.size':3,'ytick.major.size':3})
    fig=plt.figure(figsize=(10.4,3.16))
    for j,(metric,label,yt,lim) in enumerate([
        ('trace','Response variance',[0,5,10,15,20,25],(-.35,26.)),
        ('fixed_sd','IBU spread, fixed data',[0,4,8,12,16,20],(-.25,20.)),
        ('fresh_rmse','IBU RMSE, resampled data',[-1,0,1,2,3],(-1.,3.55))]):
        ax=fig.add_axes([.067+j*.323,.19,.266,.596])
        fig.text(.033+.323*j,.919,'('+chr(97+j)+')   '+label,weight='bold',fontsize=10.)
        ax.set(ylim=lim,yticks=yt,xlim=(-.45,2.45),xticks=[0,1,2],xticklabels=['40','140','200'],xlabel='Mean pileup')
        ax.grid(axis='y',color='#d3dee4',lw=.6)
        ax.axhline(0,color=ink,lw=.65)
        if not j:ax.set_ylabel('Reduction vs. single (%)')
        for view,off,mark,key in [('pf',-.092,'o','Particle flow'),('calo',.092,'s','Calorimeter')]:
            sub=[q for q in rows if q['view']==view and q['method']=='overlay' and q['baseline']=='single' and q['metric']==metric]
            assert [q['mu'] for q in sub]==['40','140','200']
            values=[float(q['reduction_pct']) for q in sub];errs=[float(q['paired_mcse_pp']) for q in sub]
            ax.errorbar(np.arange(3)+off,values,yerr=errs,fmt=mark,color=palette[view],label=key,ms=4.6,
                        lw=1.1,capsize=2.5,capthick=1.,zorder=3)
        if not j:ax.legend(ncol=2,fontsize=8.5,handlelength=1.1,handletextpad=.4,columnspacing=1.25,
                           loc='lower left',bbox_to_anchor=(-.037,.994),borderaxespad=0.)
        else:ax.text(.01,1.07,'Reduction vs. single (%)',transform=ax.transAxes,color='#536477',fontsize=8.7)
    fig.canvas.draw()
    box=fig.get_tightbbox(fig.canvas.get_renderer())
    assert box.x0>=0 and box.x1<10.4 and box.y0>=0 and box.y1<3.16
    fig.savefig(out/'figS7.png',dpi=360)
    plt.close(fig)

if __name__=='__main__':
    exp,inp,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    budget_test(inp,out)
    draw(exp,out)
