"""Verify released aggregates using only Python 3.9+ and the numerical receipts."""
from pathlib import Path
import sys,math,statistics,json,collections,hashlib
import check_ledger as ledger
from check_ledger import rows,info,groups,avg,same,require
def factorial():
    a=groups(rows('07/S19_threeway.csv'),'dataset obs reg method')
    s=groups(rows('07/S19_factors.csv'),'det mu obs reg method')
    require(len(a)==len(s)==1056,'S19 cross design')
    changes={q:set() for q in 'BCD'}
    for k,(v,) in s.items():
        old,=a[(k[0]+'_mu'+k[1],)+k[2:]]
        for p,src in [('A','history_'),('D','release_')]:
            require(same(v[p+'_w'],old[src+'w_mean']),'width discrepancy across implementations')
            for tag in ['cov','excl_1s','excl_2s']:
                require(v[p+'_'+tag]==old[src+tag],'S19 implementation count')
        for q in 'BCD':
            require(v[q+'_cov']==v['A_cov'],'coverage count changed')
            if any(v[q+'_'+z]!=v['A_'+z] for z in ['excl_1s','excl_2s']):changes[q].add(k)
    m=info('07/S19_factors.json')
    for q,tag in zip('BCD',['grid_only','budget_only','both']):
        require(len(changes[q])==m[tag+'_changed_counts'],'factor count mismatch')
    require(not changes['B']&changes['C'] and changes['B']|changes['C']==changes['D'],'factor overlap')
    print('S19     Grid sensitivity %d, budget %d, both settings %d. All four coverage columns agree.'%tuple(len(changes[q]) for q in 'BCD'))
def auxiliary():
    q=groups(rows('07/S19_auxiliary_folds.csv'),'protocol det mu obs')
    require(len(q)==36,'auxiliary 19')
    r=groups(rows('07/S22_auxiliary_folds.csv'),'det mu obs scenario')
    require(len(r)==24,'auxiliary 22')
    for (kind,det,mu,obs),g in q.items():
        require(len(g)==2 and len({v['mc'] for v in g})==2,'distinct MC')
        for v in g:
            require(int(v['shared_mc'])==0,'MC intersection')
            require(sum(int(v[t]) for t in ['shared_training','shared_cert','fit0_cert1','fit1_cert0'])==int(v['shared_target']),'target decomposition')
            if kind=='disjoint':require(int(v['shared_target'])==0,'corrected target overlap')
    for k,g in r.items():
        require(len(g)==2 and all(int(v['between_overlap'])==int(v['within_ref_q'])==0 for v in g),'S22 overlap')
    counts=[]
    for label in ('original','shared','disjoint'):
        a=[v for k,g in q.items() if k[0]==label for v in g]
        counts.append(tuple(sum(float(x['w_pu_12k'])<float(x[t]) for x in a) for t in ['w_k1_12k','w_full_6k']))
    print('Folds   PU narrower than single/full, original, reduced, disjoint',counts,'each /24. S22 keyed rows agree with overlap ledger.')
def blocks():
    a=groups(rows('03/blocks/shards.csv'),'name')
    s=list(rows('06/acceptance_by_shard.csv'))
    require(len(a)==len(s)==840,'shards')
    require(len({v['shard'] for v in s})==840,'duplicate shard')
    cost=0;seeds=set();inputs=set()
    for rec in s:
        r,=a[rec['shard'],];n=int(rec['raw'])
        require(n==int(r['n']) and rec['kept']==r['kept'],'selection counts')
        require(n==sum(int(rec[t]) for t in ['truth_present','truth_missing_detector_present','both_missing']),'filter')
        require(int(rec['truth_present'])==sum(int(rec[t]) for t in ['kept','lost_only_second','truth_without_first']),'presence')
        ds=json.loads(r['detector'])
        require(int(r['calls'])==n*len(ds) and len(ds)==int(rec['paired'])+1,'detector calls')
        require(r['hepmc_sha256'] not in inputs,'repeated input stream');inputs.add(r['hepmc_sha256'])
        for seed in [int(r['gen']),*ds]:
            require(seed not in seeds,'repeated generator or detector seed');seeds.add(seed)
        cost+=int(r['calls'])
    require(cost==4112000,'accepted production cost')
    r=groups(rows('03/blocks/retry_checks.csv'),'view')
    require(len(r)==2,'repeat views')
    for k,g in r.items():
        require(len(g)==2 and all(len({v[t] for v in g})==1 for t in ['card','features','seed','source','truth','reader','full_array']),'retry discrepancy')
        require(int(g[0]['entries'])==3000,'missing event on replay')
    a=groups(rows('03/blocks/mass_intervals.csv'),'cut scenario')
    require(len(a)==5,'mass scenarios')
    for r in rows('03/blocks/mass_summary.csv'):
        z=a[r['cut'],r['scenario']]
        require(sorted(int(w['trial']) for w in z)==list(range(20)),'independent mass block IDs')
        require(len({w['mc'] for w in z})==len({w['target'] for w in z})==20,'distinct orders')
        for k in '12':
            require(same(avg(z,'w_k'+k),r['w'+k]),'mean mass width')
            for q in z:
                l,h=float(q['lo_k'+k]),float(q['hi_k'+k])
                require(l<=h and same(h-l,q['w_k'+k]),'mass endpoints')
                check=(sum(float(o['truth']) for o in z if q['trial']!=o['trial']))/19
                require(same(check,q['leave_one_block_out']),'LOO target')
                for bit,truth in [('covered','truth'),('loo','leave_one_block_out')]+([('ref','truth_ref')] if r['scenario']=='R1' else []):
                    require(int(l<=float(q[truth])<=h)==int(q[bit+k]),'independent hit')
            for bit in ['covered','loo']+(['ref'] if r['scenario']=='R1' else []):
                require(sum(int(v[bit+k]) for v in z)==int(r[bit+k]),'independent count')
        require(sum(float(v['w_k2'])<float(v['w_k1']) for v in z)==int(r['wins']),'independent win count')
        require(same(float(r['w1'])-float(r['w2']),r['estimate']),'paired difference')
    a=groups(rows('03/blocks/W_trials.csv'),'cut tab scenario')
    require(len(a)==14,'W controls')
    rf=groups(rows('03/blocks/references.csv'),'cut tab')
    for q in rows('03/blocks/W_summary.csv'):
        cut,t,v=q['cut'],q['tab'],q['scenario']
        r,=rf[cut,t];arr=a[cut,t,v]
        require(sorted(int(w['trial']) for w in arr)==list(range(20)),'W repeats')
        for row in arr:
            l,h=float(row['lower']),float(row['upper']);truth=float(row['truth'])
            require(same(h-l,row['width']) and h>=l,'W width')
            for key,source in [('','ref'),('common_','common_ref'),('pooled_','pooled_ref')]:
                x=float(row[source])
                require(same(truth-x,row[key+'shift']) and same(l-x,row[key+'margin']),'W gap or margin')
                require(int(l>x or h<x)==int(row[key+'exclude']),'W exclusion')
            require(same(row['common_ref'],r['reference']) and same(row['pooled_ref'],r['pooled']),'common W reference')
            for key,lower,upper in [('joint_',row['ref_lo'],row['ref_hi']),('pool_joint_',r['lo'],r['hi'])]:
                l4,h4=float(row['lower04']),float(row['upper04']);u,z=float(lower),float(upper)
                require(u<=z and l4<=h4 and same(l4-z,row[key+'margin']) and same(h4-l4+z-u,row[key+'width']),'joint')
                require(int(l4>z or h4<u)==int(row[key+'exclude']),'joint exclusion')
        for name in ['width','margin','shift','joint_margin','joint_width','common_margin','common_shift','pooled_margin','pool_joint_margin']+(['pool_merged','selected_merged'] if v.startswith('ZW') else []):
            require(same(avg(arr,name),q[name]),'W mean '+name)
        for name in ['exclude','joint_exclude','common_exclude','pooled_exclude','pool_joint_exclude']:
            require(sum(int(o[name]) for o in arr)==int(q[name]),'W totals')
    a=groups(rows('03/blocks/mass_intervals.csv'),'cut scenario')
    for z in rows('03/blocks/mass_drop_one.csv'):
        keep=[v for v in a[z['cut'],z['scenario']] if v['trial']!=z['omit']]
        require(len(keep)==int(z['n']) and same(avg(keep,'w_k1')-avg(keep,'w_k2'),z['mean_gain']),'omission mean')
        require(int(z['wins'])==sum(int(q['win']) for q in keep),'omission wins')
    w=groups(rows('03/blocks/W_trials.csv'),'cut scenario tab')
    for z in rows('03/blocks/W_drop_11.csv'):
        keep=[v for v in w[z['cut'],z['scenario'],z['tab']] if v['trial']!='11']
        require(len(keep)==19 and sum(int(q['exclude']) for q in keep)==int(z['per_block']),'omission W')
    print('Blocks  840 generated shards, 4,112,000 included detector calls, 100 mass and 280 W comparisons. Omission rechecked.')
def radii(path='03/radius/',count=16):
    a=groups(rows(path+'moments.csv'),'cut scenario cap')
    outputs=list(rows(path+'holdout.csv'))
    require(len(a)==len(outputs)==count,'witness count')
    require(set(a)=={(q['cut'],q['scenario'],q['cap']) for q in outputs},'moment series')
    for q in outputs:
        subgroup=a[q['cut'],q['scenario'],q['cap']]
        z={}
        for r in subgroup:
            u=float(r['range_upper']);l=float(r['range_lower']);n=int(r['N']);sd=float(r['sd'])
            v=math.log(2/float(r['delta']))
            e=math.sqrt(2*v/n)*sd+7*(u-l)*v/(3*(n-1))
            z[r['moment']]=(max(l,float(r['mean'])-e),min(u,float(r['mean'])+e))
            require(same(z[r['moment']][0],r['lo']) and same(z[r['moment']][1],r['hi']),'empirical moment checks')
        s=float(q['s'])
        def mix(label):return (1-s)*z.get(label+'background',(0,))[0]+s*z[label+'component'][0]
        require(same(max(0.,2*mix('')-1-z['square_nominal'][1])**.5,q['B_lower']),'Pearson check')
        require(same(max(0.,mix('log_')-math.log(z['nominal'][1])),q['KL_lower']),'KL check')
    print('Radii  ',count,'variational checks from held-out moments and finite-range penalties.')
def default_check():
    path='03/radius/default_check/'
    radii(path,2)
    g=list(rows(path+'signal_shards.csv'))
    require(len(g)==12 and sum(int(u['calls']) for u in g)==18000,'default signal budget')
    keys=set();sums=collections.Counter()
    for i,u in enumerate(g):
        require(u['command'].split()[1:]==['zw','1500',str(15000001+i),str(25000001+i),'default','default','0','default_check'],'default signal keys')
        require(u['hepmc_sha256'] not in keys,'signal overlap');keys.add(u['hepmc_sha256'])
    t=list(rows(path+'test_ids.csv'));require(len(t)==132,'default test inventory')
    for u in t:sums[u['role']]+=int(u['N'])
    require(sums['sub']==sum(int(q['kept']) for q in g) and 0<sums['P']<=sums['bg']<=180000,'selected sample sizes')
    for r in rows(path+'moments.csv'):
        role={'component':'sub','background':'bg','nominal':'P'}[r['moment'].split('_')[-1]]
        require(int(r['N'])==sums[role] and same(r['delta'],.05/12),'default moment budget')
    prior=list(rows(path+'prior_fit.csv'))
    require(prior==[r for r in rows('03/radius/ids.csv') if r['cut']=='180' and r['scenario']=='ZW210'] and len(prior)==26,'unchanged classifier')
def bracket():
    p='03/bridge/'
    data=list(rows(p+'validation_shards.csv'))
    selection=info(p+'selection.json')
    require(len(data)==len({q['hepmc_sha256'] for q in data})==52,'signed residual samples')
    require(sum(int(q['calls']) for q in data)==258000,'signed residual calls')
    for i,r in enumerate(data):
        k=[int(r['gen']),*json.loads(r['detector'])]
        require(k==[16000001+i,26000001+i]+([36000001+i] if i<40 else []),'validation stream')
    n0=selection['single_n'];k=selection['misses'];pi=selection['pi'];delta=.05/561
    require(n0-k==sum(int(q['kept']) for q in data[:40])==selection['P_n'],'two-view selection')
    require(sum(int(q['kept']) for q in data[40:])==selection['W_n'],'W selection')
    # Lower binomial tail at the upper endpoint of the one-sided exact interval.
    term=math.exp(n0*math.log1p(-pi));total=term
    for i in range(k):
        term*=(n0-i)*pi/((1-pi)*(1+i));total+=term
    require(same(total,delta,1e-11) and same(selection['alpha'],delta),'selection bound')
    fits=groups(rows(p+'fit.csv'),'bridge trial')
    checks=groups(rows(p+'drift.csv'),'bridge trial')
    m=groups(rows(p+'moments.csv'),'bridge trial')
    require(len(fits)==len(checks)==len(m)==80,'signed residual counts')
    counts=collections.defaultdict(list)
    for key,(a,) in fits.items():
        q,=checks[key]
        require(float(a['historical_max_change'])<1.e-7 and q['coefficient_sha']==a['coefficient_sha'],'fit provenance')
        c=float(q['center']);z={};b=float(a['B'])
        require(0<b<=.5 and same(q['B'],b),'valid radius')
        for r in m[key]:
            j=r['term'];n=int(r['n']);u=float(r['maximum']);l=float(r['minimum'])
            require(n==selection['W_n' if j=='signal' else 'P_n'],'test rows')
            L=math.log(2/delta);s=float(r['sd']);f=float(r['mean'])
            penalty=math.sqrt(2*s*s*L/n)+7*(u-l)*L/(3*(n-1))
            z[j]=(max(l,f-penalty),min(u,f+penalty))
            require(same(z[j][0],r['lo']) and same(z[j][1],r['hi']),'recomputed tail')
            ll,uu=-float(a['ghi'])-1.e-10,1-float(a['glo'])+1.e-10
            bound=max(abs(ll-c),abs(uu-c))
            pair={'v':(-1.,1.),'cross':(-bound,bound)}.get(j,(ll,uu))
            require(same(l,pair[0]) and same(u,pair[1]),'deterministic range')
        cov=z['cross'][0]-max(x*(y-c) for x in z['v'] for y in z['nominal'])
        risk=.85*pi*(uu-ll)
        plus=b*cov-risk-.15*(z['signal'][1]-z['nominal'][0])
        minus=b*cov-risk-.15*(z['nominal'][1]-z['signal'][0])
        require(same(q['plus_margin'],plus) and same(q['minus_margin'],minus),'residual margins')
        t=int(plus>=0),int(minus>=0),int(min(plus,minus)>=0)
        require(t==tuple(int(q[r]) for r in ('positive','negative','both')),'signed decisions')
        counts[key[0]].append(t)
    summary=list(rows(p+'summary.csv'))
    require(len(summary)==len(counts)==4,'bracketing summary')
    for r in summary:
        g=counts[r['bridge']]
        require(len(g)==20 and tuple(map(sum,zip(*g)))==tuple(int(r[j]) for j in ('plus','minus','both')),'support counts')
    print('Drift   80 frozen predictors. Seven one-sided moments per predictor and one binomial limit.')
def additional():
    p=groups(rows('04/S4_additional_trials.csv'),'method trial')
    require(len(p)==15,'additional trial count')
    support=groups(rows('04/S4_histogram_mass.csv'),'method trial')
    policy=groups(rows('04/S4_support_conventions.csv'),'method trial rule')
    match=groups(rows('04/complete_matched_ids.csv'),'protocol trial')
    require(len(policy)==45 and set(support)==set(p),'S4 conventions')
    edges=(0,20,28,36,44,52,62,72,84,98,180)
    for key,series in support.items():
        ident,=match['S4',key[1]]
        gt=p[key]
        require(all(v['mc']==ident['mc'] and v['target']==ident['obs'] for v in gt),'S4 identity')
        require([int(r['replicate']) for r in series]==list(range(-1,15)),'S4 replicate sequence')
        require(len(set(r['seed'] for r in series))==16,'S4 fit seeds')
        for mode in ('raw','first_bin','renormalized'):
            a=[]
            for r in series:
                h=[float(r['p'+str(j)]) for j in range(10)]
                m=sum(h)
                require(min(h)>=0 and 0<m<=1.000000001 and same(r['mass'],m) and same(r['deficit'],max(0,1-m)),'S4 bin mass')
                if mode=='first_bin':h[0]+=max(0.,1.-m)
                if mode=='renormalized':h=[v/m for v in h]
                a.append(h)
            b=a[1:]
            mean=[statistics.mean(c) for c in zip(*b)]
            sd=[statistics.stdev(c) for c in zip(*b)]
            mx=sorted(max(abs(v-u)/max(1.e-8,s) for v,u,s in zip(t,mean,sd)) for t in b)
            crit=max(.7*mx[13]+.3*mx[14],3.3256958178380347)
            lo=[v-crit*s for v,s in zip(a[0],sd)];hi=[v+crit*s for v,s in zip(a[0],sd)]
            q,=policy[key+(mode,)]
            require(same(q['mean_width_pp'],20*crit*sum(sd)),'S4 operator band')
            for field in ('R4','R1'):
                ok=all(l<=float(g[field])<=r for l,g,r in zip(lo,gt,hi))
                require(int(ok)==int(q[field+'_hit']),'S4 operator joint coverage')
            if mode=='raw':require(all(same(g['lo'],l) and same(g['hi'],u) for g,l,u in zip(gt,lo,hi)),'S4 archived convention')
            h=a[0]
            val=sum(abs(sum(h[:i])/sum(h)-sum(float(x['R4']) for x in gt[:i]))*(edges[i+1]-edges[i-1])/2 for i in range(1,10))
            require(same(val,q['W1']),'S4 support W1')
    for r in rows('04/S4_additional.csv'):
        widths=[];hit=[0,0]
        for i in range(5):
            z=p[r['method'],str(i)]
            require(len(z)==10 and len({q['target'] for q in z})==1,'new fit')
            widths.append(100*(avg(z,'hi')-avg(z,'lo')))
            for j,t in enumerate(['R4','R1']):hit[j]+=int(all(float(v['lo'])<=float(v[t])<=float(v['hi']) for v in z))
        require(same(statistics.mean(widths),r['new_width_pp']),'new closure width')
        require(hit==[int(r['hits']),int(r['R1_hits'])],'new closure hits')
    print('S4      Verified all 240 histograms, 45 choices of bin support and grouped statistics.')
def b5():
    q=groups(rows('04/B5/refits.csv'),'key')
    result=info('04/B5/rebuilt.json');meta=info('04/B5/source.json')
    require(len(q)==5 and not meta['other_script_3_trials'],'B5 input contracts')
    v=list(rows('04/B5/metric.csv'))
    require(len(v)==10 and same(sum(float(z['as_archived'])for z in v),result['r4_100boot']['W1_GeV']),'archived CDF convention')
    require(same(sum(float(z['center_weighted'])for z in v),1.61601822254,1.e-5),'common CDF convention')
    for (k,),g in q.items():
        p,=[t for t in g if t['point']=='1'];b=[t for t in g if t['point']=='0']
        require(len(b)==100 and len({(v['shard'],v['row']) for v in b})==100,'100 bootstrap rows')
        require(len({v['seed'] for v in b})==10,'ten fit batches')
        if k=='r4':
            t=meta['r4_truth'];cur=0;v=0
            for i,hw in enumerate([20,8,8,8,8,10,10,12,14]):
                cur+=float(p['v'+str(i)])-t[i];v+=hw*abs(cur)
            a=result['r4_100boot']
            require(same(v,a['W1_GeV']) and same(p['v11'],a['W_win_pt']) and same(t[11],a['W_win_true']),'B5 point')
            se=statistics.stdev(float(t['v11']) for t in b)
            require(same(a['W_win_ci95_t'][1]-a['W_win_pt'],1.9842169515*se),'B5 t band')
        else:
            a=result['wb_100boot_pt_cal' if k.startswith('wb_pt') else 'wb_100boot_SplitA_UCB99']
            z=a['Qplus' if k.endswith('p') else 'Qminus']
            require(same(z['pt'],p['v0']) and same(z['se'],statistics.stdev(float(t['v0']) for t in b)),'B5 tilt fits')
            require(same(a['Qplus']['pt']-a['Qminus']['pt'],a['recovered_gap_GeV']),'B5 recovered difference')
    print('B5      All 500 bootstrap rows and five point-fit contracts accounted for.')
def fits():
    keys='protocol method inputs trial'
    per=groups(rows('04/complete_fit_bins.csv'),keys)
    report=list(rows('04/complete_fit_records.csv'))
    require(len(report)==len(per),'point records')
    for r in report:
        q=per[tuple(r[k] for k in keys.split())]
        require([int(v['bin']) for v in q]==list(range(10)),'fit bin order')
        for key,target in [('target','w1_target_GeV'),('sample','w1_draw_GeV'),('pure_R1','w1_R1_GeV')]:
            a=sum(float(v['point']) for v in q);b=sum(float(v[key]) for v in q)
            require(abs(a-1)<1.e-6 and abs(b-1)<1.e-6,'mass fractions')
            diff=0;contribution=0
            for left,right in zip(q,q[1:]):
                diff+=float(left['point'])/a-float(left[key])/b
                contribution+=abs(diff)*(float(right['surrogate_center'])-float(left['surrogate_center']))
            require(same(contribution,r[target]),'binned Wasserstein')
        require(same(sum(float(x['left_distance_term']) for x in q),r['left_weighted_target']),'left distances')
    inputs=groups(rows('04/complete_matched_ids.csv'),'protocol trial')
    require(len(inputs)==15 and all(len(q)==1 for q in inputs.values()),'matched sample identifiers')
    cells=list(rows('04/complete_per_bin.csv'))
    by_trial=groups(cells,keys);trial=list(rows('04/complete_box_records.csv'))
    require(len(cells)==4500 and len(by_trial)==len(trial)==450,'spectrum interval counts')
    def inside(y,k):return float(y['lo'])<=float(y[k])<=float(y['hi'])
    for r in trial:
        z=by_trial[tuple(r[k] for k in keys.split())]
        require((r['protocol'],r['trial']) in inputs,'spectrum ID missing')
        require([int(v['index']) for v in z]==list(range(10)),'box order')
        for x in z:require(same(x['width_pp'],100*(float(x['hi'])-float(x['lo']))),'per-bin width')
        require(same(avg(z,'width_pp'),r['mean_bin_width_pp']) and same(max(float(x['width_pp'])for x in z),r['max_width_pp']),'ten-bin aggregation')
        for t,s in [('target','target'),('R1','R1'),('sample','draw')]:
            require(int(r['sim_'+s])==int(all(inside(v,t) for v in z)),'box coverage '+t)
            if s!='draw':require(int(r[t+'_bins'])==sum(inside(v,t) for v in z),'pointwise hits '+t)
    agg=groups(trial,'protocol method inputs')
    for t in rows('04/complete_box_summary.csv'):
        z=agg.pop((t['protocol'],t['method'],t['inputs']))
        require(len(z)==5 and same(avg(z,'mean_bin_width_pp'),t['mean_bin_width_pp']),'five-trial means')
        for f in ['sim_target','sim_R1','sim_draw','independent_refits']:
            require(sum(int(x[f]) for x in z)==int(t[f]),'five-trial counts '+f)
    require(not agg,'unreported interval method')
    per_bin=groups(cells,'protocol method inputs index')
    require(len(per_bin)==900,'bin cells')
    for t in rows('04/complete_width_by_bin.csv'):
        z=per_bin.pop((t['protocol'],t['method'],t['inputs'],t['bin']))
        require(len(z)==5 and same(avg(z,'width_pp'),t['width_pp']),'bin average')
        for k in ['R1','target','sample']:require(int(t[k])==sum(inside(y,k) for y in z),'bin membership')
    require(not per_bin,'missing bin summary')
    print('Fits   ',len(report),'histogram errors, 450 boxes, 900 bin summaries and both references verified.')
def supports():
    for label in ('development','prospective'):
        path='05/'+label+'/'
        entries=groups(rows(path+'scores.csv'),'B arm')
        require(len(entries)==8,'support configurations')
        for q in rows(path+'two_sided.csv'):
            g=entries[q['B'],q['arm']]
            require(len(g)==2 and {z['sign'] for z in g}=={'1','-1'},'support sign')
            for z in g:
                b,v,u=[float(z[k]) for k in ['B','threshold','ucb']]
                cap=float(z['cap'])
                require(float(z['max_score'])<=cap+1.e-10 and 0<=u<=cap+1.e-10,'bounded signed score')
                require(same(160*(math.sqrt((1+b*b)*u)-v),z['upper_GeV']),'support transformation')
            for metric in ['upper_GeV','plugin_GeV']:
                require(same(sum(float(z[metric]) for z in g),q[metric]),'sum of supports')
    print('Dual    Both experiments include all 32 signed residual-support entries.')
def witness():
    moments=groups(rows('witness/moments_by_block.csv'),'cut tilt sign')
    require(len(moments)==8,'two cut, two tilt, two sign')
    for t in ['180','210']:
        f=info('witness/fixed_split_'+t+'.json');a=list(rows('witness/population_'+t+'.csv'))
        tests=groups(rows('witness/critics_'+t+'.csv'),'tilt')
        require(len(a)==2 and f['overlap_uid']==0,'witness split')
        for r in a:
            first=[];mass=[]
            for sig in ('plus','minus'):
                v=moments[t,r['tilt'],sig]
                require([q['block'] for q in v]==[str(i) for i in range(13,18)],'block identities')
                total=lambda k:math.fsum(float(z[k]) for z in v)
                n=total('n');e=math.exp(-7*float(r['c']));log=math.log(4/float(r['delta']))
                require(n==float(r['n']),'moment sample size')
                def bound(k,R):
                    var=(total(k+k)-total(k)**2/n)/(n-1)
                    return math.sqrt(2*var*log/n)+7*R*log/(3*(n-1))
                U=min(1.,total('U')/n+bound('U',1-e**2))
                V=max(e,total('V')/n-bound('V',1-e))
                require(same(max(0,U/V**2-1)**.5,r[sig+'_B_upper']),'bounded radius')
                require(same(total('Vh_GeV')/total('V'),r[sig]),'tilt mean')
                require(same(total('log_at_limit'),-math.log(float(r['delta'])),1.e-5),'signed limit')
                first.append(total('first_h_GeV')/total('first'))
                mass.append(total('first_m_reco')/total('first'))
            require(same(first[0]-first[1],r['gap_first']),'same-weight truth')
            require(same(r['delta'],.05/16) and int(r['n'])==int(f['n_test']),'tilt count and budget')
            require(same(float(r['plus'])-float(r['minus']),r['gap']),'weighted gap')
            require(same(float(r['plus_lower'])-float(r['minus_upper']),r['gap_lower']),'weighted lower limit')
            g=tests[r['tilt'],];require(len(g)==5,'critic count')
            require(same(mass[0]-mass[1],next(v['delta_score'] for v in g if v['score']=='raw_mass')),'reco mass')
            for z in g:
                require(0<=float(z['auc'])<=1 and same(float(z['auc_hi'])-float(z['auc_lo']),3.92*float(z['se_auc'])),'AUC')
    print('Tilts   Weighted gaps, limits, populations and classifier arithmetic checked.')
def decision(dir_):
    from retention import summarize
    q=list(rows(dir_+'/pilot_retention.csv'))
    for r in q:
        u=summarize(r,*[float(r[k]) for k in ['single','full','overlay']])
        for k,v in u.items():
            require((r[k]=='' if v is None else same(r[k],v)),'pilot retention '+k)
    for z in rows(dir_+'/pilot_retention_summary.csv'):
        g=[v for v in q if z['study']==v['study'] and z['obs'] in ('all',v['obs'])]
        require(len(g)==int(z['n']),'pilot cases')
        for k in ('paired','pure_only','constant'):
            h=[v for v in g if v['obs_fraction']]
            require(same(avg(g,k+'_scaled_error_pp'),z[k+'_mean_scaled_pp']),'pilot scale error')
            if h:require(same(100*avg(h,k+'_decision_error'),z[k+'_mean_decision_pct']),'pilot choice error')
def confirm():
    p='witness/confirmation/'
    a=list(rows(p+'new_shards.csv'))
    require(len(a)==len({q['hepmc_sha256'] for q in a})==60,'independent confirmation sample')
    require(sum(int(z['calls'])for z in a)==360000,'added production cost')
    original={int(b) for r in rows('03/blocks/shards.csv')for b in [r['gen'],*json.loads(r['detector'])]}
    add={int(b) for r in a for b in [r['gen'],*json.loads(r['detector'])]}
    require(not original&add and len(add)==180,'fresh seeds')
    by=groups(rows(p+'per_shard.csv'),'tilt sign');fits=groups(rows(p+'stakes.csv'),'tilt sign')
    m=groups(rows(p+'moment.csv'),'tilt sign')
    require(len(by)==len(fits)==len(m)==4,'confirmation family')
    for key,(q,) in m.items():
        z=by[key];k=fits[key];tot=lambda col:math.fsum(float(t[col])for t in z)
        require(len(z)==60 and len(k)==8 and tot('n')==float(q['n']),'independent receipt count')
        require(same(tot('mass_sum')/tot('sum_w')*160,q['estimate_GeV']),'normalized mean')
        require(same(tot('log_at_limit') if 'log_at_limit' in z[0] else tot('log_mean'),math.log(240),1.e-5),'mean inversion')
        c=float(q['c']);g=1+.465**2;m0=float(q['m'])
        C=max(x*y-g*m0*(x+y)+g*m0*m0 for x in (1.,math.exp(-7*c)) for y in (1.,math.exp(-7*c)))
        require(same(C,q['max_U']) and max(float(t['max_U']) for t in z)<=C+1e-10,'corner bound')
        require(same(tot('ww')-2*g*m0*tot('sum_w')+g*m0*m0*tot('n'),tot('sum_U'),1.e-7),'crossed moment')
        s=[];l=0
        for j,r in enumerate(k):
            require(int(r['stake_id'])==j and 0<float(r['b'])*C<=.95000001,'stake')
            v=tot('logK_'+str(j))
            require(same(v,r['full_logK']),'log capital')
            s.append(math.log(float(r['initial']))+v);l+=float(r['initial'])
        loge=max(s)+math.log(sum(math.exp(i-max(s)) for i in s))
        require(same(l,1) and same(loge,q['logE']) and int(loge>=math.log(240))==int(q['membership']),'mixture')
    for z in rows(p+'gap.csv'):
        p1=m[z['tilt'],'plus'][0];p2=m[z['tilt'],'minus'][0]
        require(same(float(p1['estimate_GeV'])-float(p2['estimate_GeV']),z['gap']),'confirmation gap')
        require(same(float(p1['mean_limit'])-float(p2['mean_limit']),z['lower']),'confirmation limits')
        require(int(z['confirm_both'])==min(int(p1['membership']),int(p2['membership'])),'membership joint')
    tests=list(rows(p+'direct_tests.csv'))
    require(len(tests)==4,'direct test count')
    for v in tests:
        pv=(int(v['extreme'])+1)/20000
        require(int(v['randomizations'])==19999 and same(v['p_value'],pv) and int(v['reject'])==int(pv<=1/240),'permutation rule')
        require(int(v['overlap'])==0 and int(v['n_each'])==min(12000,int(v['pass_plus']),int(v['pass_minus'])),'distinct acceptance samples')
    follow=groups(rows(p+'mass_receipts.csv'),'tilt mode sign')
    for q in rows(p+'mass_comparison.csv'):
        g=[follow[q['tilt'],q['mode'],i] for i in ('1','-1')]
        require(all(len(z)==60 and sum(int(a['n']) for a in z)==int(q['n']) for z in g),'mass receipts')
        for k,s in [('truth_GeV','sum_truth'),('reco_GeV','sum_readout')]:
            val=[avg(z,s)/avg(z,'sum_w') for z in g]
            require(same(val[0]-val[1],q[k]),'crossed readout')
        require(same(float(q['truth_GeV'])-float(q['reco_GeV']),q['delta_GeV']),'truth versus second readout')
    for i in (21,57):
        u=info('witness/rechecks/f%02d_180_sim_00.json'%i)
        v,=[r for r in a if r['name']==u['key']]
        require(u['source']==u['rerun']==v['features'] and u['same_hepmc']==v['hepmc_sha256'],'readout retry')
    print('New tilt check   Four membership checks, four signed limits and four permutation decisions verified.')
def instruments():
    p='06/native/'
    a=info(p+'control_check.json')
    require(a['instrumentation_pass'] and a['stock_instrumented_identical'],'stock program')
    require(a['packed_stock_fields']==770 and a['calo_checks']==350,'instrument fields')
    checks={r['tag']:r for r in a['ledger']}
    require(checks['stock']['tsv_sha256']==checks['instrumented']['tsv_sha256'],'fresh control identity')
    require(checks['new_keys']['calls']==10 and checks['new_keys']['nmb']==200 and a['n_new_views']==420,'five events')
    meta=info(p+'tracking_scope.json')
    require(meta['scope']=='instrumentation_only' and meta['gain_with_occupancy'] is None and meta['production_tier'] is None,'control scope')
    for k,f in [('identity','control_views.csv'),('response','control_summary.csv')]:
        require(hashlib.sha256((ledger.d/p/f).read_bytes()).hexdigest()==meta[k],'instrument record '+k)
    q=groups(rows(p+'control_views.csv'),'mu model')
    check=list(rows(p+'control_summary.csv'))
    require(len(q)==len(check)==24,'stress scenarios')
    for h in check:
        g=q[h['mu'],h['model']]
        require(len(g)==int(h['views']) and len(set(t['pilot_ordinal'] for t in g))==5,'five events, repeated views')
        require(len({(t['pilot_ordinal'],t['shower'],t['overlay']) for t in g})==len(g),'unique pilot views')
        for typ in ('hs','pu'):
            total=sum(int(t[typ+'_n']) for t in g)
            lost=sum(int(t[typ+'_loss']) for t in g)
            require(total==int(h[typ+'_n']) and lost==int(h[typ+'_lost']),'track losses')
            if total:require(same(lost/total,h[typ+'_fraction']),'track percentage')
            if h['mu']=='0':require(lost==0,'null response')
        v=[abs(float(t['groomed_shift'])) for t in g if t['groomed_shift']!='']
        require(len(v)==int(h['passed_pairs']) and sum(x>0 for x in v)==int(h['groomed_changed']),'pilot acceptance')
        require(same(max(v),h['max_abs_groomed']) and same(statistics.median(v),h['median_abs_groomed']),'pilot shift')
        if h['mu']=='0':require(max(v)==0,'zero pileup')
    print('Native  Five-event instrument test only. 770 linked fields and 420 views. No tracking width claim.')
def stock_control():
    x=info('06/native/historical_stock_run.json')
    cuts=list(rows('06/native/paired_control_same_hepmc.csv'))
    y=list(rows('06/native/stock_summary.csv'))
    require(len(x['jobs'])==17 and x['hard_calls']==164,'stock hard calls')
    for v in ('0.5','1.0','2.0'):
        a=[r for r in cuts if r['tag']=='matched_cut_'+v]
        b=[r for r in y if r['test']=='original_hepmc_'+v]
        require(len(a)==7 and len(b)==5,'original hard input channels')
        for key in ('exact_fields','fields','equal_rows'):
            other={'exact_fields':'exact_fields','fields':'n_fields','equal_rows':'exact_rows'}[key]
            require(sum(int(q[key]) for q in a)==sum(int(q[other])for q in b),'same-file cross-check')
    print('Stock   Rechecked 120 original-input and 44 regenerated-input transport calls.')
def native(level):
    root='06/native/tier_'+str(level)
    q=info(root+'/verification.json')
    cost=list(rows(root+'/timings.csv'))
    require(len(cost)==level*80==len({v['job'] for v in cost}),'transport tasks')
    require(sum(int(x['calls']) for x in cost)==5750*level==q['hard_total']==q['applied_shower_tuples'],'hard calls')
    require(sum(int(x['gen_events']) for x in cost)==8000*level==q['event_digests'],'generator events')
    require(sum(int(x['used']) for x in cost)==4000*level,'accepted events')
    require(list(rows(root+'/seeds.csv'))==list(rows(root+'/calo/seeds.csv')),'nominal PF vs Calo splits')
    for dir_,nt in [(root,2160),(root+'/calo',480)]:
        w=list(rows(dir_+'/widths.csv'))
        require(len(w)==nt,'native trials')
        k='model target obs method';a=groups(w,k)
        for v in w:
            l,h,t=[float(v[z]) for z in ['lo','hi','reference']]
            require(h>=l and same(h-l,v['width']) and int(l<=t<=h)==int(v['hit']),'native endpoint')
            require(int(v['n_fit'])+int(v['n_cert'])==int(v['n']) and int(v['data_fit'])+int(v['data_cert'])==level*750,'sample size')
        for r in rows(dir_+'/summary.csv'):
            key=tuple(r[z] for z in k.split());g=a[key]
            one=a[key[:3]+('k1_24k',)];two=a[key[:3]+('full_12k',)]
            require(sorted(int(v['trial'])for v in g)==list(range(20)) and same(r['width'],avg(g,'width')),'native means')
            delta=avg(one,'width')-avg(g,'width')
            require(same(r['single_gain'],delta) and sum(int(v['hit']) for v in g)==int(r['hit_count']),'native gains')
            if r['retention_pct']:require(same(r['retention_pct'],100*delta/(avg(one,'width')-avg(two,'width')),1e-5),'retention')
        decision(dir_)
    small=list(rows(root+'/small_folds.csv'))
    require(len(small)==4*level,'independent small comparisons')
    for g in small:
        for arm in ['single','overlay','full']:
            require(same(g[arm],float(g[arm+'_hi'])-float(g[arm+'_lo'])),'smaller endpoints')
    print('Native  Tier',level,'of 8. Verified nominal and perturbed endpoints, call budgets and disjoint smaller arms.')
def check(root,partial=False):
    ledger.d=root
    factorial();auxiliary();decision('07')
    for filename,f in [('03/blocks/W_summary.csv',blocks),('03/radius/holdout.csv',radii),('04/S4_additional.csv',additional),
                       ('03/radius/default_check/holdout.csv',default_check),('03/bridge/summary.csv',bracket),('04/B5/refits.csv',b5),('04/complete_fit_bins.csv',fits),('05/prospective/two_sided.csv',supports),
                       ('witness/moments_by_block.csv',witness),('witness/confirmation/direct_tests.csv',confirm)]:
        if not (root/filename).is_file() and partial:
            print('Pending',filename)
        else:f()
    tiers=[n for n in [1,2,4,8] if (root/'06/native'/f'tier_{n}'/'small_folds.csv').exists()]
    if tiers:native(max(tiers))
    elif not partial or (root/'06/native/tracking_scope.json').is_file():instruments()
    if not partial or (root/'06/native/stock_summary.csv').is_file():stock_control()
    else:print('Pending native stock replays')
if __name__=='__main__':
    check(Path('evidence') if len(sys.argv)==1 or sys.argv[1].startswith('-') else Path(sys.argv[1]),'--partial' in sys.argv)
