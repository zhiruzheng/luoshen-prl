"""Rebuild denominators, mass conventions and stochastic-component shares."""
from lab import *
import math
d=out/'08'
nom,obs=inputs()
pass_cut=lambda y:(y[:,1]>250)&(y[:,5]<2.)
a=pass_cut(nom['Y1']);b=pass_cut(nom['Y2']);z=nom['X'][:,0]
rows=[]
for first in (0,1):
    for second in (0,1):
        take=(a==first)&(b==second)
        rows.append(dict(pass1=first,pass2=second,n=int(take.sum()),sum_mass=float(z[take].sum()),sum_clip=float(np.clip(z[take],0,160).sum())))
assert sum(q['n'] for q in rows)==47999
table(d/'acceptance_cross.csv',rows)
print('All discordant, only 1, only 2, fraction among 1',sum(a^b),sum(a&~b),sum(b&~a),sum(a&~b)/sum(a))
mom=[]
for mode in ['raw','clip160']:
    def transform(x):return x.clip(0,160) if mode=='clip160' else x
    for role,x,y in [('nominal',nom['X'],nom['Y1']),('R1',obs[0]['X'],obs[0]['Y']),('R3',obs[2]['X'],obs[2]['Y'])]:
        u,v=transform(x[:,0]),transform(y[:,0])
        for label,t in [('truth',u),('reco',v),('response',v-u)]:
            mom.append(dict(mode=mode,sample=role,quantity=label,n=len(t),mean=t.mean(),sd=t.std(ddof=1),
                se=t.std(ddof=1)/math.sqrt(len(t)),sha=digest(t,'<f8')))
table(d/'generator_moments.csv',mom)
comp=[]
for v in mom:
    if v['sample']!='R3':continue
    for q in mom:
        if q['sample'] not in ['R1','nominal'] or q['mode']!=v['mode'] or q['quantity']!=v['quantity']:continue
        diff=v['mean']-q['mean'];se=math.hypot(v['se'],q['se'])
        comp.append(dict(mode=v['mode'],comparison='R3 minus '+q['sample'],quantity=v['quantity'],difference=diff,se=se,
                         normal_lo=diff-1.96*se,normal_hi=diff+1.96*se))
table(d/'generator_contrasts.csv',comp)
anova=data('v9_geant4_closure')['part2_anova_and_pilot']['full_anova_py8']
s=[]
for k,q in sorted(anova.items()):
    if 'mu140_' not in k and 'mu200_' not in k:continue
    v={j:q[j] for j in ['n_eval','M','A','VS','VB','VSB','Vtot']}
    assert abs(v['M']-v['A']-v['Vtot'])<1.e-8 and abs(v['Vtot']-v['VS']-v['VB']-v['VSB'])<1.e-8
    s.append(dict(cell=k,**v,stochastic_overlay_pct=100*(v['VB']+v['VSB'])/v['Vtot'],total_shower_pct=100*v['VS']/v['M']))
assert len(s)==20
table(d/'variance_denominators.csv',s)
