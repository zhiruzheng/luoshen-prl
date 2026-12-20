"""Rebuild the allocation tables and panels from the public verification branch.

Run python allocation_results.py CHECKOUT OUTPUT where CHECKOUT contains
verification/evidence and results from the f8c73a8 verification release.
"""
from pathlib import Path
import csv, gzip, hashlib, json, math, sys, statistics as stat
base, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
ev=base/'verification'/'evidence'
inputs={}
def record(p):
    inputs[str(p.relative_to(base)).replace('\\','/')]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def records(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(record(p),'rt',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def data(key):
    return json.loads(record(base/'results'/('real_cpp_'+key+'.json')).read_bytes())
def write(name,items):
    with (dest/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def near(a,b):
    assert math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-8),(a,b)
cases=('R1_Real_Closure','R2_Real_A14','R3_Real_Herwig7','R4_Real_BoostedW_BSM','R5_Real_Herwig7_JES25','R5_strict_P0_to_P_CRN')
attempts=records(ev/'08/attempt_trials.csv')
schedules=records(ev/'08/attempt_summary.csv')
direct=records(ev/'01/paired_direct.csv')
matched=records(ev/'01/matched_trials.csv')
rows=[]
def centers(protocol,case,arm,rr,j=''):
    assert len(rr)==20 and set(int(r['trial']) for r in rr)==set(range(20))
    e=[];width=[];hits=0
    for r in rr:
        l,u,t=[float(r[x]) for x in ('lo'+j,'hi'+j,'truth')]
        assert math.isfinite(l+u+t) and l<=u
        near(u-l,float(r['w'+j if j else 'width']))
        hits+=int(l<=t<=u)
        width.append(u-l)
        e.append((l+u)/2-t)
    rows.append(dict(protocol=protocol,case=case,arm=arm,n=len(rr),hits=hits,width=stat.mean(width),
                     midpoint_error=stat.mean(e),sd_error=stat.stdev(e),rmse=math.sqrt(stat.mean(d*d for d in e))))
for s in schedules:
    z=[r for r in attempts if (r['cut'],r['scenario'])==(s['cut'],s['scenario'])]
    assert all(r['k1_calls']==r['k2_calls']=='32000' and r['n_obs']=='12000' for r in z)
    for j,arm in [('1','single'),('2','paired')]:
        centers('attempts',s['cut']+' '+s['scenario'],arm,z,j)
        near(rows[-1]['width'],float(s[arm]))
    near(100*(1-rows[-1]['width']/rows[-2]['width']),float(s['gain_pct']))
    assert sum(float(r['w1'])>float(r['w2']) for r in z)==int(s['wins'])
assert len(rows)==10
for protocol,table,arms in [('historical',direct,['k1','k2']),('aligned',matched,['k1','k2','flci_split'])]:
    for name in cases:
        for arm in arms:
            centers(protocol,name,arm,[r for r in table if r['case']==name and r['method']==arm])
write('mass_centers',rows)
for r in rows:
    if r['protocol']=='attempts' or r['case']==cases[-1]:
        print(r['protocol'],r['case'],r['arm'],*(f"{r[k]:.3f}" for k in ['width','midpoint_error','sd_error','rmse']))
profiles=data('v6_profli_closures')['block3_profiled_jes_r5']['R5_HW7_JES25']
pr=[]
for name in ('profiled_mm_kl_20tr','profiled_omnifold_8tr'):
    q=profiles[name];m=q['mean_mass']
    pr.append(dict(method=name,n=m['n_trials'],truth=m['truth'],bias=m['bias'],sd=m['sd'],rmse=m['rmse'],
                   width=q['ci_width_mean'],hits=q['cov_'+str(m['n_trials'])+'tr']))
write('profile_fits',pr)
# S19: read the two-sided endpoints, not exclusion counts or rounded means.
s19=records(ev/'07/S19_history_intervals.csv.gz')
original=records(ev/'07/S19_production_reaggregated.csv')
obs=['mean_mSD','mean_mass','W_2D_mSD_smooth','W_2D_smooth']
gain=[]
for mu in ('40','140','200'):
    for h in obs:
        def subset(r):return r['reg']=='r1' and r['mu']==mu and r['det']=='pf' and r['obs']==h
        widths={}
        for arm in ('k1_24k','full_12k','pu_12k'):
            rr=sorted([r for r in s19 if subset(r) and r['method']==arm],key=lambda r:int(r['trial']))
            assert [int(r['trial']) for r in rr]==list(range(100))
            v=[float(r['hi'])-float(r['lo']) for r in rr]
            assert min(v)>0
            check,=[float(r['w_mean']) for r in original if subset(r) and r['method']==arm]
            near(stat.mean(v),check)
            widths[arm]=stat.mean(v)
        a,b,c=widths.values()
        gain.append(dict(mu=mu,query=h,single=a,full=b,overlay=c,full_pct=100*(1-b/a),overlay_pct=100*(1-c/a),retained_pct=100*(a-c)/(a-b)))
write('qcd_widths',gain)
for r in gain[-4:]:print(r['query'],*(round(x,5) for x in list(r.values())[2:]))
cost=records(ev/'07/cost_full_precision.csv')
cost=[r for r in cost if r['basis']=='preselected' and r['mu']=='200' and r['method'] in ('full','pu12','pu_eqtot')]
write('costs',cost)
print([(x['method'],x['with_pilot_h']) for x in cost])
guard=records(base/'results/r5_audit/guard_summary.csv')
templates=records(base/'results/r5_audit/template_summary.csv')
resp=[]
for view in ('pf','calo'):
    z={r['k']:r for r in guard if r['cell']==view+'_mu200' and r['obs']=='mean_mSD'}
    for mode in ('transport','templates'):
        if mode=='transport':
            a,b=[float(z[k]['w_mean']) for k in ('k1_24k','full_12k')]
            if view=='pf':assert all(int(z[k]['fallback_count'])==20 for k in ('k1_24k','full_12k'))
        else:
            u,=[r for r in templates if r['view']==view and r['mu']=='200' and r['obs']=='mean_mSD' and r['alpha']=='0.05']
            a,b=float(u['single']),float(u['paired'])
        resp.append(dict(view=view,mode=mode,single=a,full=b,gain_pct=100*(1-b/a)))
write('response_widths',resp)
print(resp)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
ink='#172d42';orange='#b34e20';teal='#00776e';blue='#245b99';pale='#dceaf9';grey='#627586';red='#ab3544'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'text.color':ink,'axes.labelcolor':ink,
    'axes.edgecolor':ink,'axes.linewidth':.6,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8.,
    'ytick.labelsize':8.,'mathtext.fontset':'dejavusans','legend.fontsize':7.6,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.axisbelow':True,
    'xtick.major.size':3.,'ytick.major.size':3.,'grid.color':'#cdd8e0','grid.linewidth':.45,
    'legend.frameon':False,'savefig.facecolor':'white'})
def save(fig,name):
    fig.canvas.draw()
    bb=fig.get_tightbbox(fig.canvas.get_renderer())
    w,h=fig.get_size_inches()
    assert bb.xmin>=0 and bb.ymin>=0 and bb.xmax<=w and bb.ymax<=h,(name,bb.bounds,w,h)
    fig.savefig(dest/(name+'.png'),dpi=375)
    plt.close(fig)
def panel(fig,x,title):
    fig.text(x,.934,title,fontsize=9.75,weight='bold')
def localkey(ax,n=2):
    ax.legend(loc='lower left',bbox_to_anchor=(-.035,1.02),ncol=n,borderaxespad=0,
              handlelength=1.3,handletextpad=.38,columnspacing=1.25,fontsize=7.7)
def ticks(ax,labels):
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(axis='y',length=0,pad=4)
    ax.grid(axis='x')
fig=plt.figure(figsize=(11.0,3.17))
a,b,c=[fig.add_axes([x,.194,w,.579]) for x,w in ((.077,.219),(.421,.226),(.791,.197))]
panel(fig,.013,'(a)   Equal detector attempts')
panel(fig,.339,'(b)   Matching the truth spectrum')
panel(fig,.694,'(c)   Particle content and readout')
ticks(a,[s['cut']+'   '+s['scenario'] for s in schedules])
a.axhspan(2.5,4.5,color='#f3f6f8',zorder=-2)
for i,s in enumerate(schedules):
    x,y=map(float,(s['single'],s['paired']))
    a.plot([x,y],[i,i],color='#a9bbc8',lw=1.6)
    for val,label,clr,m in [(x,'Single',grey,'s'),(y,'Paired',teal,'o')]:
        a.scatter([val],[i],color=clr,marker=m,s=21,zorder=5,label=label if not i else None)
    a.text(11.64,i,f"{float(s['gain_pct']):.1f}%",ha='right',va='center',fontsize=7.95,color=teal)
a.set(xlim=(5.9,11.8),xticks=[6,7,8,9,10],xlabel='Mean full width (GeV)')
a.text(.99,1.07,'Gain',color=teal,transform=a.transAxes,ha='right',weight='bold',fontsize=7.6)
localkey(a)
proj=records(ev/'08/projection.csv')
ticks(b,['Residual tilt','Rematched','Mass tilt'])
for i,(key,part) in enumerate([('residual',''),('residual','_matched'),('mass_control','')]):
    q,=[u for u in proj if u['tilt']=='bootstrap' and u['mode']==key and u['grid']=='mass_1' and u['fold']=='all']
    for label,t,name,clr,m in [('Particle level',-.17,'truth',teal,'o'),('Reconstructed',.17,'reco',orange,'s')]:
        x=float(q[name+part]);err=float(q[name+part+'_se'])
        b.hlines(i+t,0,x,color=clr,lw=1.2,alpha=.55)
        b.errorbar(x,i+t,xerr=err,color=clr,marker=m,ms=3.9,capsize=2,lw=1.05,label=label if not i else None)
        b.text(x+.24,i+t,f'{x:.2f}',va='center',color=clr,fontsize=7.7)
b.set(xlim=(0,5.87),xticks=range(6),xlabel='Mean mass shift (GeV)')
localkey(b)
t=data('witness_truth_genparticle_autopsy')['witnesses']['B_0.465']['truth_GenParticle_14']
h=data('step1_autopsy_and_obs_k2')['part1a_witness_autopsy']['B_0.465']['reco_15D_indep_seed_Y2_shifts']
metrics=[('Neutral hadrons',t['n_nhad_gen']),('Soft particles',t['n_soft2_gen']),('Neutral mass',t['m_neut_gen']),
         ('Outer energy',t['f_outer05_gen']),('Reco. neutral share',h['f_E_nhad']),('Reco. mass',h['Mass']),(r'Missing $p_T$',h['MET_mag'])]
ticks(c,[x for x,_ in metrics])
c.axvline(0,color=ink,lw=.7);c.axhline(3.5,ls=':',color=grey,lw=.9)
for i,(_,x) in enumerate(metrics):
    v=x['delta_in_sd']
    c.barh(i,v,height=.58,color=teal if i<4 else orange,label={0:'Particle level',4:'Reconstructed'}.get(i))
    c.text(v+(.007 if v>=0 else -.007),i,f'{v:+.3f}',va='center',ha='left' if v>=0 else 'right',fontsize=7.)
c.set(xlim=(-.124,.254),xticks=[-.1,0,.1,.2],xlabel='Mean shift / nominal SD')
localkey(c)
save(fig,'fig1')
fig=plt.figure(figsize=(11.1,3.22))
a,b,c=[fig.add_axes([x,.19,w,.594]) for x,w in ((.085,.234),(.432,.212),(.768,.215))]
panel(fig,.009,'(a)   Run 2, mean jet mass')
panel(fig,.362,'(b)   QCD at pileup 200')
panel(fig,.699,'(c)   Response uncertainty at pileup 200')
ticks(a,['R1  Closure','R2  A14','R3  Herwig','R4  Mixture','R5  Plug-in','R5  CRN'])
a.axhspan(3.5,5.5,color='#f3f6f8',zorder=-2)
for i,case in enumerate(cases):
    z={r['arm']:r['width'] for r in rows if r['protocol']=='aligned' and r['case']==case}
    a.plot([z['k1'],z['k2']],[i-.21,i+.21],color='#aebfc9',lw=1)
    for key,label,off,col,m in [('k1','Single',-.21,grey,'s'),('flci_split','Split FLCI',0,orange,'^'),('k2','Paired',.21,teal,'o')]:
        a.scatter(z[key],i+off,color=col,marker=m,s=17,label=label if not i else None,zorder=4)
    a.text(16.83,i,f"{100*(1-z['k2']/z['k1']):.1f}%",va='center',ha='right',fontsize=7.65,color=teal)
a.set(xlim=(5.6,17.03),xticks=[6,8,10,12,14],xlabel='Mean full width (GeV)')
localkey(a,3)
a.text(.991,1.07,'Gain',color=teal,transform=a.transAxes,ha='right',weight='bold',fontsize=7.6)
ticks(b,[r'Mean $m_{\rm SD}$',r'Mean $m_J$',r'$m_{\rm SD},\ \tau_{21}$ score',r'$m_J,\ \tau_{21}$ score'])
for i,r in enumerate(gain[-4:]):
    for off,k,col,label in [(-.175,'full_pct',blue,'Full pair'),(.175,'overlay_pct',teal,'Pileup only')]:
        v=r[k]
        b.barh(i+off,v,height=.30,color=col,label=label if not i else None)
        b.text(v+.42,i+off,f'{v:.1f}',color=col,va='center',ha='left',fontsize=7.7)
b.set(xlim=(0,21.8),xticks=[0,5,10,15,20],xlabel='Width reduction vs. single (%)')
localkey(b)
ticks(c,['PF, broad','PF, two scales','Calo, broad','Calo, two scales'])
c.axhspan(1.5,3.5,color='#f3f6f8',zorder=-2)
for i,r in enumerate(resp):
    for off,k,col,m,label in [(-.15,'single',grey,'s','Single'),(.15,'full',blue,'o','Full pair')]:
        v=r[k]
        c.hlines(i+off,10,v,color=col,alpha=.42,lw=1.)
        c.scatter(v,i+off,marker=m,color=col,s=18,label=label if not i else None,zorder=5)
        c.text(v+.48,i+off,f'{v:.2f}',color=col,va='center',ha='left',fontsize=7.4)
c.set(xlim=(11,26.4),xticks=[12,15,18,21,24],xlabel=r'Full width for mean $m_{\rm SD}$ (GeV)')
localkey(c)
save(fig,'fig4')
def trial(upper,ratio,large=False):
    t=data('k2_delphes_showdown')['regimes']
    x=t[cases[3]]['trials'][0]
    y=np.array(x['theta_true'][:10]);r=np.asarray(t[cases[0]]['trials'][0]['theta_true'][:10])
    lo,hi=[np.array(x['LQM_W2_k2'][s][:10]) for s in ('lo_sim','hi_sim')]
    assert np.all((y>=lo)&(y<=hi)&(r>=lo)&(r<=hi)) and min(y)>0
    pts=[('Paired fit',x['mm_pt'][:10],None,None,teal,'^',-.16),
         ('OmniFold',x['of_pt'][:10],x['of_lo_sim_t0'][:10],x['of_hi_sim_t0'][:10],red,'o',.12)]
    if large:pts+=[('IBU',x['ibu_pt10'],x['ibu_lo_sim10'],x['ibu_hi_sim10'],blue,'s',.32)]
    edges=np.arange(11)-.5
    for ax,den in [(upper,np.ones(10)),(ratio,y)]:
        ax.stairs(hi/den,edges,baseline=lo/den,fill=True,color=pale)
        ax.stairs(hi/den,edges,baseline=None,color='#96b5d6',lw=.85)
        ax.stairs(lo/den,edges,baseline=None,color='#96b5d6',lw=.85)
        ax.stairs(r/den,edges,baseline=None,lw=1.2,ls=(0,(3.,1.9)),color=orange)
        ax.stairs(y/den,edges,baseline=None,lw=1.5,color=ink)
        for label,p,l,h,c,m,off in pts:
            p=np.array(p)
            if l is None:e=None
            else:e=np.asarray([p-l,h-p])/den
            ax.errorbar(np.arange(10)+off,p/den,yerr=e,markersize=3.3 if not large else 5.,linestyle='none',marker=m,color=c,mew=.75,
                        elinewidth=.95,capsize=1.7,zorder=5,markerfacecolor='white' if m=='s' else c)
        ax.set_xlim(-.5,9.5)
        ax.yaxis.grid(True)
    upper.set_ylim(0,max(hi)*1.20)
    upper.set_ylabel('Bin probability')
    upper.set_xticks(np.arange(10));upper.tick_params(labelbottom=False)
    upper.yaxis.set_major_locator(MultipleLocator(.10))
    ratio.set_ylim(0,np.ceil((hi/y).max()*2)/2+.15)
    ratio.set_yticks([0,1,2,3,4]);ratio.set_ylabel('Ratio to R4')
    labels=['0–20','20–28','28–36','36–44','44–52','52–62','62–72','72–84','84–98','≥98']
    ratio.set_xticks(np.arange(10),labels,rotation=0 if large else 42,ha='center' if large else 'right')
    ratio.set_xlabel('Particle-level jet mass bin (GeV)')
    keys=[Patch(facecolor=pale,edgecolor='#96b5d6',label='Paired KL box'),Line2D([0],[0],color=ink,lw=1.5,label='R4 truth'),Line2D([0],[0],color=orange,ls='--',lw=1.2,label='R1 truth')]
    keys+=[Line2D([0],[0],color=c,ls='',marker=m,markersize=4,markerfacecolor='white' if m=='s' else c,label=lab) for lab,_,_,_,c,m,_ in pts]
    if large:
        upper.legend(handles=keys,ncol=3,loc='upper right',columnspacing=1.2,handlelength=1.6,borderpad=.35,bbox_to_anchor=(1,1.013),fontsize=8.)
    else:
        upper.legend(handles=keys,ncol=1,loc='upper right',handlelength=1.5,fontsize=6.85,labelspacing=.43,borderaxespad=.13,bbox_to_anchor=(1.01,1.025))

fig=plt.figure(figsize=(7.5,3.26))
a=fig.add_axes([.117,.435,.863,.505]);b=fig.add_axes([.117,.169,.863,.235])
trial(a,b,True)
save(fig,'trial_s4')
(dest/'input_hashes.json').write_text(json.dumps(inputs,indent=2,sort_keys=True)+'\n',encoding='utf8')
