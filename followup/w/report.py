"""Public reanalysis. Python 3.9+ using only the standard library."""
import csv, gzip, json, math, statistics, hashlib, os, sys, tempfile
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('LS_SHIP',HERE.parents[1]))
EV=ROOT/'verification/evidence'
R=HERE/'results'
def read(f):
    with (gzip.open if f.suffix=='.gz' else open)(f,'rt',encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def write(p,z):
    with p.open('w',newline='',encoding='utf8') as s:
        w=csv.DictWriter(s,list(z[0]),lineterminator='\n')
        w.writeheader();w.writerows(z)
def mean(x):return statistics.mean(x)
def near(x,y,tol=1e-10):
    if not math.isclose(float(x),float(y),abs_tol=tol,rel_tol=tol):raise ValueError((x,y,tol))
def prob(k,n,p):return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
def ci(k,n):
    def inv(m,tail):
        l,r=0.,1.
        for _ in range(65):
            p=(l+r)/2.
            if prob(m,n,p)>tail:l=p
            else:r=p
        return (l+r)/2.
    return (0. if k==0 else inv(k-1,.975),1. if k==n else inv(k,.025))
def signed(r):
    a,b,l,h=[float(r[k]) for k in ('lo','hi','reflo','refhi')]
    assert 0<=a<=b<=1 and 0<=l<=h<=1
    return dict(width=b-a,joint_width=b-a+h-l,margin=a-h,upper_gap=b-l,up=int(a>h),down=int(b<l),excluded=int(a>h or b<l))
def key(r):return (r['study'],int(r['cut']),int(r['score']),r['hypothesis'],int(r['trial']))
def W(study,folder):
    rows=read(R/(study+'_rows.csv'))
    sides=read(R/(study+'_sides.csv'))
    source=read(EV/'08/quota_trials.csv')
    ref={(int(z['cut']),int(z['tab'])):z for z in read(EV/'03/blocks/references.csv')}
    old={(int(z['cut']),int(z['table']),z['scenario'],int(z['trial'])):z for z in source if z['scale']=='as_released' and z['table'] in ('7','10') and z['cut']!='0'}
    sides_by={(key(r),r['method'],r['side']):r for r in sides}
    assert len(rows)==480 and len(sides_by)==len(sides)==800
    sets=defaultdict(dict)
    maxdev=0
    for r in rows:
        mode,c,t,h,i=key(r);a=r['method']
        assert study==mode and c in (180,210) and t in (7,10) and h in ('null','injected') and 0<=i<20
        assert a in ('k2','k1','split_flci') and a not in sets[key(r)]
        assert (int(r['arm_calls']),int(r['scale_calls']),int(r['obs_n']),float(r['B']),float(r['alpha']))==(32000,2000,12000,.376,.04)
        rr=ref[c,t]
        for k,col in [('reflo','lo'),('refhi','hi'),('ref','pooled'),('ref_n','n')]:near(r[k],rr[col])
        assert r['ref_sha']==rr['ref_hash']
        base=old[c,t,'ZW'+str(c) if h=='injected' else 'sameBG',i]
        assert r['mc']==base['mc'] and r['scale_hash']==base['scale_hash']
        if mode=='matched':
            for u in ('q','q_tr','q_ce','label_sha'):assert r[u]==base[u]
            assert int(r['second_tr'])==int(base['sig_tr']) and int(r['second_ce'])==int(base['sig_ce'])
            if a=='k2':
                for col in ('lo','hi','width','margin'):
                    gap=abs(float(r[col])-float(base['weighted_'+col])/100)
                    maxdev=max(maxdev,gap)
                    assert gap<2e-9
                assert int(r['excluded'])==int(base['weighted_exclude'])
        else:
            assert (r['second_tr'],r['second_ce'])==('450','1350')
        for u,x in signed(r).items():near(r[u],x)
        if a!='split_flci':
            for side,k in [('upper','hi'),('lower','lo')]:
                d=sides_by[key(r),a,side]
                assert float(d['min_factor'])>0 and float(d['D'])>0
                v=sum(float(d[f]) for f in ['mean_s','mean_g','constant','log_penalty','bend_s','bend_q'])
                near(v,d['value']);near(float(d['log_penalty']),math.log(50)/float(d['D']))
                near(r[k],min(1.,v) if k=='hi' else max(0.,-v))
        else:
            d=sides_by[key(r),a,'flci']
            cen,hw,bias,se=map(float,[d['center'],d['halfwidth'],d['bias'],d['se']])
            near(r['hi'],min(1.,cen+hw));near(r['lo'],max(0.,cen-hw))
            near(.5*(math.erf((hw-bias)/se/math.sqrt(2))+math.erf((hw+bias)/se/math.sqrt(2))),.96,1e-8)
        sets[key(r)][a]=r
    assert len(sets)==160
    for k,arr in sets.items():
        for col in ('q','q_tr','q_ce','mc','scale_hash','label_sha','reflo','refhi','sim_seed'):
            assert len(set(z[col] for z in arr.values()))==1
        for col in ['sim_train','sim_eval','coef']:assert arr['split_flci'][col]==arr['k1'][col]
    if study=='power':
        assert len({q['k2']['q'] for q in sets.values()})==80
        for c in [180,210]:
            for h in ('null','injected'):
                for i in range(20):
                    assert sets[study,c,7,h,i]['k2']['q']==sets[study,c,10,h,i]['k2']['q']
    summary=[];comparisons=[]
    for c in [180,210]:
        for t in (7,10):
            for label in ('null','injected'):
                zs=[sets[study,c,t,label,i] for i in range(20)]
                for a in ('k1','k2','split_flci'):
                    sel=[x[a] for x in zs]
                    vals=dict(study=study,cut=c,score=t,hypothesis=label,method=a,n=20)
                    for item in ('lo','hi','width','joint_width','margin','upper_gap'):
                        vals[item]=mean(float(z[item]) for z in sel)
                    for item in ('up','down','excluded'):vals[item]=sum(int(z[item]) for z in sel)
                    l,u=ci(vals['excluded'],20)
                    vals.update(rate=vals['excluded']/20,binom_lo=l,binom_hi=u)
                    summary.append(vals)
                for a in ('k1','split_flci'):
                    def diff(name):return [float(x['k2'][name])-float(x[a][name]) for x in zs]
                    wins=diff('excluded');p=wins.count(1);m=wins.count(-1)
                    z=dict(study=study,cut=c,score=t,hypothesis=label,baseline=a,n=20,k2_only=p,other_only=m,
                        both=sum(int(x['k2']['excluded'])*int(x[a]['excluded']) for x in zs),neither=wins.count(0)-sum(int(x['k2']['excluded'])*int(x[a]['excluded']) for x in zs),
                        k2_narrower=sum(u<0 for u in diff('width')),higher_lower_bound=sum(u>0 for u in diff('margin')),
                        delta_width=mean(diff('width')),delta_margin=mean(diff('margin')),delta_midpoint=mean(diff('margin'))+.5*mean(diff('width')),
                        delta_exclusion=mean(wins),mc_p=min(1.,2*prob(min(m,p),m+p,.5)),holm='')
                    comparisons.append(z)
    # Descriptive paired comparisons. Adjust separately within each study
    # for eight injected cut / score / baseline combinations.
    keep=[r for r in comparisons if r['hypothesis']=='injected']
    last=0
    for i,z in enumerate(sorted(keep,key=lambda x:x['mc_p'])):
        z['holm']=last=min(1.,max(last,(len(keep)-i)*z['mc_p']))
    write(folder/(study+'_summary.csv'),summary);write(folder/(study+'_contrasts.csv'),comparisons)
    print(study,len(rows),'records, side reconstructions',len(sides),'old K=2 discrepancy' if study=='matched' else '',maxdev if study=='matched' else '')
    for z in summary:
        if z['hypothesis']=='injected':
            print(z['cut'],z['score'],z['method'],round(z['width']*100,3),round(z['margin']*100,3),z['excluded'])
    print('Null exclusions by setting', [r['excluded'] for r in summary if r['hypothesis']=='null'])
def hist(folder):
    a=read(R/'extra.csv');z=[]
    for tag in ('archived','regenerated'):
        for score in ('7','10'):
            b=[q for q in a if q['pool']==tag and q['score']==score]
            assert len(b)==20 and len({r['trial'] for r in b})==20
            for q in b:
                near(float(q['lo'])-float(q['ref']),q['margin'])
                near(float(q['hi'])-float(q['lo']),q['width'])
                assert int(q['excluded'])==int(float(q['lo'])>float(q['ref']) or float(q['hi'])<float(q['ref']))
            z.append(dict(pool=tag,score=score,ref=b[0]['ref'],n=len(b),width=mean(float(q['width']) for q in b),
                margin=mean(float(q['margin']) for q in b),excluded=sum(int(q['excluded']) for q in b)))
    write(folder/'extra_summary.csv',z)
    d=EV/'04'
    rr=read(d/'complete_per_bin.csv');ff=read(d/'complete_fit_bins.csv')
    zz=[t for t in rr if t['protocol']=='S4' and t['method']=='archive_KL']
    assert len(zz)==50
    fits={(q['trial'],q['bin'],q['method']):q for q in ff if q['protocol']=='S4' and q['method'] in ('archive_OF','archive_IBU','archive_MM')}
    for q in zz:
        for k in ('target','R1'):assert float(q['lo'])<=float(q[k])<=float(q['hi'])
        for fit in ('archive_OF','archive_IBU','archive_MM'):
            f=fits[q['trial'],q['index'],fit]
            near(q['target'],f['target']);near(q['R1'],f['pure_R1'])
            q[fit]=f['point']
    write(folder/'s4_boxes_and_fits.csv',zz)
    print('S4: all',len(zz),'bin intervals contain both spectra.')
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions must be enabled')
    folder=HERE/'results'
    if len(sys.argv)>1 and sys.argv[1]=='--write':
        hist(folder);W('matched',folder)
        if (R/'power_rows.csv').is_file():W('power',folder)
    else:
        with tempfile.TemporaryDirectory() as td:
            q=Path(td);hist(q);W('matched',q);W('power',q)
            for f in q.glob('*.csv'):
                a,b=read(f),read(R/f.name)
                assert len(a)==len(b)
                for x,y in zip(a,b):
                    assert set(x)==set(y)
                    for k in x:
                        if x[k]!=y[k]:near(x[k],y[k])
            print("All published tables agree.")
