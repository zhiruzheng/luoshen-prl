"""Only Python's standard library is needed to recompute public numerical checks.

Run with the reproduction workspace as current directory. The optional full
checks require the final independent-cohort and tracking results.
"""
import csv,math,hashlib,sys,statistics,gzip,json,itertools,collections
from pathlib import Path
def require(ok,why):
    if not ok:raise ValueError(why)
def rows(f):
    handle=gzip.open if str(f).endswith('.gz') else open
    with handle(d/f,'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def info(f):return json.loads((d/f).read_bytes())
def groups(rr,keys):
    q=collections.defaultdict(list)
    for r in rr:q[tuple(r[k] for k in keys.split())].append(r)
    return q
def avg(q,k):return statistics.fmean(float(v[k]) for v in q)
def same(a,b,tol=1.e-8):return math.isclose(float(a),float(b),abs_tol=tol,rel_tol=1.e-12)
def hits(rr):
    require(len(rr)==20 and sorted(int(q['trial']) for q in rr)==list(range(20)),'trial index')
    count=0
    for q in rr:
        l,t,h,w=[float(q[k]) for k in ('lo','truth','hi','width')]
        require(all(map(math.isfinite,[l,t,h,w])) and h>=l and same(h-l,w),'invalid interval')
        count+=int(l<=t<=h)
    return count
def coverage():
    src=list(rows('01/paired_direct.csv'))+list(rows('01/external_replay.csv'))
    a=groups(src,'case method');s=list(rows('01/verified_S56.csv'))
    require(len(s)==36 and len(src)==600 and len(a)==30,'shape')
    checks=0
    for row in s:
        g=a[row['case'],row['method']]
        require(hits(g)==int(row['hits']) and same(avg(g,'width'),row['archive_width'],1.e-6),'coverage or width mismatch')
        require(all(same(y['truth'],row['truth']) for y in g),'truth drift')
        if row['table']=='S6' and row['method']=='k2':
            miss=[dict(x) for x in g];miss[0]['truth']=float(miss[0]['hi'])+1
            require(hits(g)==20 and hits(miss)==19,'literal hit count regression')
            checks+=1
    require(checks==6,'miss tests')
    a=groups(rows('01/matched_trials.csv'),'case method')
    require(len(a)==30,'aligned shape')
    for row in rows('01/matched_summary.csv'):
        g=a[row['case'],row['arm']]
        require(hits(g)==int(row['hits']) and same(avg(g,'width'),row['mean_width']),'aligned protocol')
    print('S5/S6   36 historical rows, 600 unique intervals, 6 induced misses returned 19/20. Aligned protocol checked separately.')
def ordering():
    s=groups(rows('02/V6_comparison.csv'),'mode k')
    for label,k in [('fixed','000'),('refresh','all'),('shuffle','all'),('wfirst','000')]:
        a=groups(rows(f'02/v6_{label}_{k}.csv'),'k')
        for arm in ['1','2']:
            z=s[label,arm][0];g=a[arm,]
            require(len(g)==int(z['n']) and same(avg(g,'W1'),z['W1']),'V6 score')
            require(sum(int(q['fallback']) for q in g)==int(z['fallback']),'fallback')
            require(all(q['fallback']==q['unit'] for q in g),'unit flag')
            for v in ['fit_w','fit_bg','val_w','val_bg']:require(same(avg(g,v),z[v]),'class counts')
    print('V6      All eight arm/order records match. Fallback and selection frequencies are replay results.')
def controls():
    a=groups(rows('03/kinematic/trials.csv'),'tab signal')
    for q in rows('03/kinematic/summary.csv'):
        g=a[q['tab'],q['signal']]
        require(len(g)==20 and sum(float(v['lower'])>float(v['ref']) for v in g)==int(q['up']),'matched control')
        require(same(avg(g,'margin'),q['margin']) and same(avg(g,'width'),q['width']),'margin or width')
    n=0
    all_controls=(d/'03/component_full.csv').is_file()
    for q in rows('03/component_full.csv' if all_controls else '03/old_and_regenerated.csv'):
        g=list(rows('03/splits/{version}_{mc_regenerated}_{bg_regenerated}_{case}_{tab}.csv'.format(**q)))
        require(len(g)==20,'control draws')
        for col in ['own_ref','ref']:
            ct=sum(float(z['lower'])>float(z[col]) or float(z['upper'])<float(z[col]) for z in g)
            require(ct==int(q['exclude_own' if col=='own_ref' else 'exclude']),'count mismatch')
        n+=1
    require(n==(96 if all_controls else 36),'control design incomplete')
    print('W      ',n,'component controls plus 6 coarsened-kinematics controls verified.')
def spectra():
    a=groups(rows('04/full_scale_trial0.csv'),'bin')
    require(len(a)==10,'ten bins')
    for k,(x,) in a.items():
        require(all(float(x['paired_kl_lo'])<=float(x[j])<=float(x['paired_kl_hi']) for j in ('r1','r4')),'box membership')
        require(same(float(x['paired_kl_hi'])/float(x['r4']),x['ratio_hi']),'ratio scale')
    prefix='complete_' if (d/'04/complete_per_bin.csv').is_file() else ''
    b=groups(rows('04/'+prefix+'per_bin.csv'),'protocol trial method inputs')
    for rec in rows('04/'+prefix+'box_records.csv'):
        g=b[tuple(rec[k] for k in ['protocol','trial','method','inputs'])]
        require(len(g)==10 and same(avg(g,'width_pp'),rec['mean_bin_width_pp']),'spectrum width')
        for t in ['target','R1','draw']:
            column='sample' if t=='draw' else t
            require(int(rec['sim_'+t])==int(all(float(x['lo'])<=float(x[column])<=float(x['hi']) for x in g)),'spectrum coverage')
    print('Figure 1',len(b),'complete ten-bin comparisons verified against both references.')
def dual():
    a=b=c=0.;B=.465
    for r,(u,pu),(v,pv) in itertools.product((-1.,1.),*(((-20.,.005),(0.,.99),(20.,.005)),)*2):
        p=.5*pu*pv;z=(r+(u+v)/2)/math.sqrt(3.)
        a+=p*z*z;b+=p*max(0.,z+1.75)**2;c+=p*(r+u+1/B)*(r+v+1/B)
    proxy=2*(math.sqrt((1+B*B)*b)-1.75);replacement=2*(math.sqrt((1+B*B)*c)-1/B)
    require(same(a,1) and same(b,3.8965252521) and proxy<2*B and same(replacement,2*B),'counterexample')
    print('Dual    proxy %.10f, attainable %.3f, paired moment %.3f'%(proxy,2*B,replacement))
def detector():
    source=list(rows('06/PF_shards.csv'))
    require(len(source)==24 and sum(int(r['n']) for r in source)==40000,'PF input coverage')
    require(all(r['nominal_output_equals_prior'] in ('1','True') for r in source),'nominal reproduction')
    m=groups(rows('06/jet_response.csv'),'test observable')
    require(int(m['original_JES','m'][0]['bin_migrations'])==1237 and int(m['original_JES','mSD'][0]['bin_migrations'])==0,'legacy JES')
    g=groups(rows('06/PF_trials.csv'),'signal tab variant')
    for s in rows('06/PF_exclusions.csv'):
        a=g[s['signal'],s['table'],s['variation']]
        require(len(a)==20 and same(avg(a,'width'),s['width']) and same(avg(a,'margin'),s['margin']),'PF summaries')
        hits=0
        for r in a:
            u,v,q=map(float,(r['lower'],r['upper'],r['ref']))
            require(same(u-q,r['margin']) and same(v-u,r['width']),'PF endpoints')
            hits+=int(u>q or v<q)
        require(hits==int(s['n_exclusions']),'PF counts')
    require(len(g)==20,'PF controls')
    print('PF      24 nominal shard checks and 400 shifted or reference interval records verified.')
def cost():
    t=info('07/stageB_timing.json');k=groups(rows('07/microbench.csv'),'mu')
    H=t['exact_g4_s']['mean'];G=t['generation_ms']['mean']/1000
    for r in rows('07/cost_both_versions.csv'):
        B=float(k[r['mu'],][0]['Cb_ms'])/1000
        a=int(r['raw']);p=int(r['pilot_raw'])
        hard=int(r['hard']);v=int(r['views'])
        require(same((a*G+H*hard+B*v)/3600,r['marginal_h']) and same(p*(G+2*H+4*B)/3600,r['pilot_h']),'cost equation')
        require(int(r['hard_with_pilot'])==hard+2*p and same(float(r['pilot_h'])+float(r['marginal_h']),r['with_pilot_h']),'pilot cost')
    print('Costs   Generation, detector, overlay and fresh pilot totals agree.')
def stageB():
    ix='det mu obs reg method'
    samples=groups(rows('07/production_trials.csv.gz'),ix)
    chunks=groups(rows('07/production_chunks.csv'),ix)
    require(len(samples)==len(chunks)==1056,'S19 unique cells')
    indices={}
    for k,g in samples.items():
        require(sorted(int(x['trial']) for x in g)==list(range(100)),'S19 trial IDs')
        indices[k]={int(x['trial']):float(x['width']) for x in g}
    del samples
    for q in rows('07/S19_production_reaggregated.csv'):
        k=tuple(q[f] for f in ix.split())
        require(same(statistics.mean(indices[k].values()),q['w_mean']),'S19 means')
        for src,dst in [('hit','cov'),('exclude1','excl_1s'),('exclude2','excl_2s')]:
            require(sum(int(v[src]) for v in chunks[k])==int(q[dst]),'S19 cell totals')
    counts=collections.defaultdict(lambda:[0,0,0]);worst=0.
    for q in rows('07/S19_history_intervals.csv.gz'):
        k=tuple(q[f] for f in ix.split());i=int(q['trial']);z=indices[k].pop(i)
        l,h,t,ref=[float(q[f]) for f in ['lo','hi','truth','py8']]
        require(l<=h and same(h-l,z,1.e-7),'S19 replay mismatch')
        worst=max(worst,abs(h-l-z));g=counts[k,i//10*10];g[0]+=int(l<=t<=h)
        if q['reg']=='r4_excl':
            g[1]+=int(float(q['lo_one_sided'])>ref);g[2]+=int(l>ref or h<ref)
    require(not any(indices.values()),'S19 incomplete replay')
    for k,ch in chunks.items():
        for x in ch:
            require(counts[k,int(x['start'])]==[int(x[f]) for f in ['hit','exclude1','exclude2']],'chunk mismatch')
    timing=list(rows('07/shards.csv'))
    require(len(timing)==520 and sum(int(z['n_raw']) for z in timing)==62000 and sum(int(z['g4_calls']) for z in timing)==104000,'shard counts')
    require(sum(int(z['n_pass']) for z in timing)==51106,'retained')
    require(info('07/library_summary.json')['rows']==20000 and sum(1 for _ in rows('07/mb_segment_hashes.csv'))==40,'MB inventory')
    m=info('07/S22_event_check.json')
    print('S19     105,600 widths. Maximum replay deviation %.4g. All 10,560 chunk-summary checks passed.'%worst)
    print('Stage B 520 shards, 104,000 calls, 51,106 retained rows. The raw files are held separately.')
    source={}
    for typ in ['archive','replay']:
        key='det mu obs reg trial method'.split();p=f'07/S22_{typ}.csv.gz'
        with gzip.open(d/p,'rb') as h:require(hashlib.sha256(h.read()).hexdigest()==m[typ],'S22 csv digest')
        for x in rows(p):
            id_=tuple(x.pop(q) for q in key);cell={z:float(v) for z,v in x.items()}
            if typ=='archive':
                require(id_ not in source,'nonunique trial');source[id_]=cell
            else:
                require(source.pop(id_)==cell,'S22 mismatch')
                l,h,t=cell['lo_2s'],cell['hi_2s'],cell['true_delta']
                require(l<=h and (l<=t<=h)==cell['cov_2s'] and (l>0 or h<0)==cell['excl_2s'] and (cell['margin_1s']>0)==cell['excl_1s'],'S22 endpoints')
        if typ=='archive':require(len(source)==60000,'trial count')
    require(not source,'incomplete S22 replay')
    print('S22     60,000 keyed rows, all numerical fields and endpoint indicators agree.')
if __name__=='__main__':
    d=Path(sys.argv[1]) if len(sys.argv)>1 else Path('evidence')
    coverage();ordering();controls();spectra();dual();detector();stageB();cost()
