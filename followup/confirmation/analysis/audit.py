"""Read-only audit from the public source ledger and new derived tables. Run without python -O."""
import csv,sys,os,hashlib,math,json,itertools
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
repo=Path(os.environ.get('LS_SHIP',base.parent/'issue_round2/release'))
ev=repo/'verification/evidence'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def sig(v,dt='<i8'):
    return hashlib.sha256(np.ascontiguousarray(v,dtype=dt).tobytes()).hexdigest()
def intervals(z,alpha):
    n=float(z['n']);m=float(z['mean']);s=float(z['sd'])
    a,b=float(z['L']),float(z['H'])
    assert n>1 and int(n)==n and a<=m<=b and s>=0
    k=math.log(2/alpha)
    h=math.sqrt(2*k*s*s/n)+k*7*(b-a)/(3*(n-1))
    return max(m-h,a),min(m+h,b)
def certificate(z):
    alpha=.05/1400
    lohi={}
    for name,q in z.items():
        lohi[name]=intervals(q,alpha)
        for k,b in zip(('lo','hi'),lohi[name]):eq(q[k],b)
    return lohi
def p0check():
    v=base/'p0'
    rr=read(v/'frozen.csv')
    key=lambda r:(r['cut'],r['setting'],int(r['trial']),int(r['k']))
    assert len(rr)==len(set(map(key,rr)))==200
    published={(r['cut'],r['scenario'],int(r['trial'])):r for r in read(ev/'08/attempt_trials.csv')}
    originals=read(ev/'03/blocks/shards.csv')
    assert len(originals)==len({z['gen'] for z in originals})==840
    ids={}
    for cut in ('180','210'):
        for tag in ('sim','bg','zw','alt'):
            if tag=='alt' and cut=='210':continue
            groups=[]
            for i in range(20):
                prefix=('a' if tag=='alt' else 'r')+f'{i:02d}_{cut}_{tag}_'
                pieces=sorted([r for r in originals if r['name'].startswith(prefix)],key=lambda z:z['name'])
                assert pieces
                groups.append(np.concatenate([int(z['gen'])*10000+np.arange(int(z['n'])) for z in pieces]))
            for i in range(20):
                ids[cut,tag,i]=sig(np.concatenate([x for j,x in enumerate(groups) if j!=i]))
    m=read(v/'moments.csv'); assert len(m)==800
    for r in rr:
        cut,tag,i,k=key(r);raw=published[cut,tag,i]
        assert r['train']==raw[f'k{k}_tr'] and r['eval']==raw[f'k{k}_ce'] and r['q']==raw['q'] and r['sd_hash']==raw['sd_sha']
        for z in ('lo','hi'):eq(r[z],raw[z+str(k)])
        assert r['p_hash']==ids[cut,'sim',i] and r['target_hash']==ids[cut,dict(R1='bg',R2='alt',R4='zw')[tag],i]
        z={q['term']:q for q in m if key(q)==key(r)}
        assert len(z)==4
        for name in z:assert int(z[name]['n'])==(57000 if tag=='R4' else 311600) if name=='target' else int(z[name]['n'])==684000
        s=certificate(z)
        b=float(raw['B']);eq(b,r['B']);assert 0<b<.5
        f=.15 if tag=='R4' else 1.
        eq(f,r['fraction']);eq(.05/1400,r['alpha'])
        c=float(r['center'])
        eq(z['v']['L'],-1);eq(z['v']['H'],1)
        L,H=map(float,(z['p']['L'],z['p']['H']))
        for what in ('L','H'):eq(z['target'][what],z['p'][what])
        eq(z['cross']['H'],max(H-c,c-L));eq(z['cross']['L'],-max(H-c,c-L))
        cov=min(x-(y-c)*v for x,y,v in itertools.product(s['cross'],s['p'],s['v']))
        lo=min(f*(t-p) for t,p in itertools.product(s['target'],s['p']))
        hi=max(f*(t-p) for t,p in itertools.product(s['target'],s['p']))
        eq(cov,r['rho_cov']);eq(160*b*cov,r['certified_budget_GeV'])
        eq(160*(b*cov-hi),r['plus_GeV']);eq(160*(b*cov+lo),r['minus_GeV'])
        eq(160*f*(float(z['target']['mean'])-float(z['p']['mean'])),r['drift_GeV'])
        assert int(r['both'])==int(b*cov>=max(hi,-lo))
    summaries=read(v/'summary.csv');assert len(summaries)==10
    for x in summaries:
        r=[q for q in rr if all(q[n]==x[n] for n in ('cut','setting','k'))]
        eq(len(r),20);eq(len(r),x['n'])
        for col,pas in [('plus_GeV','positive'),('minus_GeV','negative')]:
            eq(min(float(a[col]) for a in r),x['smallest_'+col])
            eq(sum(float(a[col])>=0 for a in r),x[pas])
        eq(sum(int(a['both']) for a in r),x['both'])
        eq(np.mean([float(a['drift_GeV']) for a in r]),x['average_drift_GeV'])
    print('P0 checked 200 frozen fits, 400 endpoints, 800 moments, 400 signed margins and held-out IDs.')
def signed(lo,hi,rl,rh):
    assert 0<=lo<=hi<=1 and 0<=rl<=rh<=1
    return int(lo>rh),int(hi<rl)
def wcheck():
    w=base/'w'
    rr=read(w/'rows.csv');sides=read(w/'sides.csv');shards=read(w/'shards.csv')
    assert len(rr)==192 and len(sides)==320 and len(shards)==640
    plans=(base/'confirmation32.jobs').read_text().splitlines()
    assert plans==[s['command'] for s in shards]
    assert len(set(s['hepmc_sha256'] for s in shards))==640
    used=set()
    for q in shards:
        k=[int(v) for v in q['command'].split()[3:5]+q['command'].split()[7:8] if v!='0']
        assert not used.intersection(k) and len(set(k))==len(k)
        used.update(k)
    ref,=[r for r in read(repo/'followup/w/results/references.csv') if r['cut']=='210' and r['tab']=='7']
    def ids(i,t):
        a=[]
        for q in shards:
            if not q['name'].startswith(f'c{i}_{t}_'):continue
            y=np.delete(np.arange(int(q['n'])),[int(k) for k in q['failed_indices'].split()])
            assert len(y)==int(q['kept'])
            a.append(int(q['gen'])*10000+y)
        return np.concatenate(a)
    arms=['k1','k2','split_flci']
    for i in range(100,132):
        cms=ids(i,'sim');idx=np.random.default_rng(55000+211*i).permutation(len(cms)-2000)[:32000]
        u=cms[2000:][idx]
        rng=np.random.default_rng(76100000+210000+i)
        ix=np.r_[rng.permutation(np.r_[0:2550,10200:10650]),rng.permutation(np.r_[2550:10200,10650:12000])]
        for h in ('injected','null'):
            y=(ids(i,'null')[:12000] if h=='null' else np.r_[ids(i,'back')[:10200],ids(i,'sig')[:1800]])[ix]
            mask=lambda r:r['trial']==str(i) and r['hypothesis']==h
            matches={r['method']:r for r in rr if mask(r)}
            assert sorted(matches)==arms
            assert matches['k1']['coef_sha']==matches['split_flci']['coef_sha']
            assert len({q['truth'] for q in matches.values()})==1
            for a,r in matches.items():
                m=16000 if a=='k2' else 32000
                assert r['scale_ids']==sig(cms[:2000]) and r['sim_train']==sig(u[:m//4]) and r['sim_eval']==sig(u[m//4:m])
                assert r['q_train']==sig(y[:3000]) and r['q_eval']==sig(y[3000:]) and r['q_strata']==sig(ix>=10200,'i1')
                assert r['ref_sha']==ref['ref_hash'] and r['cut']=='210' and r['score']=='7'
                assert r['selected_reads']=='32000' and r['calibration']=='2000' and float(r['alpha'])==.04 and float(r['B'])==.376
                l,b,rl,rh,t=map(float,[r[k] for k in ('lo','hi','reflo','refhi','truth')])
                eq(rl,ref['lo']);eq(rh,ref['hi']);eq(l-rh,r['margin']);eq(b-l,r['width']);eq(b-l+rh-rl,r['joint_width'])
                up,down=signed(l,b,rl,rh)
                assert (up,down,up+down)==tuple(int(r[k]) for k in ('up','down','excluded'))
                eq((b+l)/2-t,r['midpoint_error']);eq(int(l<=t<=b),r['sample_contains'])
                s={x['side']:x for x in sides if mask(x) and x['method']==a}
                if a=='split_flci':
                    q=s['flci'];c,se,bb,hw=[float(q[k]) for k in ['center','se','bias','halfwidth']]
                    eq(l,max(0,c-hw));eq(b,min(1,c+hw))
                    assert abs(sum(math.erf((hw+v)/(se*math.sqrt(2))) for v in [bb,-bb])/2-.96)<1.e-8
                else:
                    for side,v in s.items():
                        terms=sum(float(v[z]) for z in ['mean_s','mean_g','constant','log_penalty','bend_s','bend_q'])
                        assert float(v['min_factor'])>0
                        eq(v['log_penalty'],math.log(50)/float(v['D']))
                        if side=='lower':eq(l,max(0,-terms))
                        else:eq(b,min(1,terms))
    for row in read(w/'summary.csv'):
        z=[v for v in rr if v['method']==row['method'] and row['hypothesis']==v['hypothesis']]
        assert len(z)==32
        for k in ('width','margin','joint_width'):eq(row[k],np.mean([float(r[k]) for r in z]))
        for k in ('up','down','excluded','sample_contains'):eq(row[k],sum(int(r[k]) for r in z))
        e=np.array([float(r['midpoint_error']) for r in z])
        eq(row['midpoint_rmse'],np.sqrt(np.mean(e*e)));eq(row['midpoint_bias'],e.mean())
    for row in read(w/'comparisons.csv'):
        def vec(arm,key):
            v=[r for r in rr if r['method']==arm and r['hypothesis']==row['hypothesis']]
            assert [int(r['trial']) for r in v]==list(range(100,132))
            return np.array([float(r[key]) for r in v])
        def diff(k):return vec('k2',k)-vec(row['baseline'],k)
        e=diff('excluded');a,b=int(sum(e>0)),int(sum(e<0))
        eq(a,row['paired_only']);eq(b,row['other_only'])
        eq(min(1,2*sum(math.comb(a+b,j) for j in range(min(a,b)+1))/2**(a+b)),row['p_two_sided'])
        eq(diff('margin').mean(),row['delta_margin']);eq(diff('width').mean(),row['delta_width'])
    print('W checked 640 shards, 32 independent blocks, 192 intervals and their paired contrasts.')
if __name__=='__main__':
    assert __debug__
    if 'w' not in sys.argv:p0check()
    if 'p0' not in sys.argv:wcheck()
