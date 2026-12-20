"""Offline second-review receipts. All computations use the standard library."""
import csv,sys,math,statistics,collections,itertools
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parents[2]
ev=root/'evidence'
dest=ev/'08'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def group(rows,keys):
    ans=collections.defaultdict(list)
    for r in rows:ans[tuple(r[s] for s in keys.split())].append(r)
    return ans
def fld(q,k):return [float(x[k]) for x in q]
def avg(q,k):return mean(fld(q,k))
def total(q,k):return sum(int(r[k]) for r in q)
def only(rows,keys):
    g=group(rows,keys)
    assert all(len(q)==1 for q in g.values())
    return {a:b[0] for a,b in g.items()}
def near(a,b,tol=2e-9):
    return math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol)
def agree(a,b,name):
    assert near(a,b),(name,a,b)
def save(name,rows):
    path=dest/(name+'.csv')
    if '--check' in sys.argv:
        old=read(path)
        assert len(rows)==len(old) and len(rows)>0
        for r,x in zip(rows,old):
            assert set(x)==set(r)
            for k,a in r.items():
                assert str(a)==x[k] or (type(a)==float and near(x[k],a)),(name,k,x[k],a)
    else:
        with path.open('w',newline='',encoding='utf8') as f:
            y=csv.DictWriter(f,fieldnames=list(rows[0]))
            y.writeheader();y.writerows(rows)
    print(name,len(rows))

def attempts():
    rows=read(dest/'attempt_trials.csv');rec=read(dest/'attempt_eligibility.csv')
    assert len(only(rows,'cut scenario trial'))==100
    elig=group(rec,'cut role')
    assert len(only(rec,'trial cut role'))==180
    for r in read(ev/'06/acceptance.csv'):
        c=elig[r['threshold'],r['cohort']]
        assert len(c)==20
        for x,y in [('raw','raw'),('selected','kept'),('first_lost','truth_without_first'),('first_only','lost_only_second')]:
            agree(total(c,x),r[y],y)
    for r in rows:
        assert r['empty']=='0' and r['single_check']=='1'
        assert int(r['k1_calls'])==int(r['k2_calls'])==32000 and int(r['n_obs'])==12000
        for k in '12':
            lo,hi,truth=map(float,[r['lo'+k],r['hi'+k],r['truth']])
            assert 0<=lo<=hi<=160 and int(lo<=truth<=hi)==int(r['hit'+k])
            agree(hi-lo,r['w'+k],'width')
        d=float(r['w1'])-float(r['w2'])
        agree(d,r['diff'],'advantage');assert (d>0)==int(r['win'])
    res=[]
    for (cut,scenario),r in sorted(group(rows,'cut scenario').items()):
        assert len(r)==20 and set(fld(r,'trial'))==set(range(20))
        a=avg(r,'w1');b=avg(r,'w2');diff=fld(r,'diff');d=mean(diff)
        se=statistics.stdev(diff)/math.sqrt(20);t=2.093024054408263
        res.append(dict(cut=cut,scenario=scenario,n=len(r),single=a,paired=b,gain_pct=100*(1-b/a),wins=total(r,'win'),
            hits1=total(r,'hit1'),hits2=total(r,'hit2'),min_GeV=min(diff),mean_GeV=d,mean_t_lo=d-t*se,mean_t_hi=d+t*se,
            missed1=total(r,'k1_missed'),missed2=total(r,'k2_missed'),missedq=total(r,'q_missed')))
    save('attempt_summary',res)

def quotas():
    t=read(dest/'quota_trials.csv');s=read(dest/'quota_scores.csv')
    keys='trial cut scenario table scale arm'
    rows=only(t,keys);sides=only(s,keys+' side')
    base=only(read(ev/'03/bridge/fit.csv'),'bridge trial')
    m=only(read(ev/'03/blocks/mass_intervals.csv'),'trial cut scenario')
    w=only(read(ev/'03/blocks/W_trials.csv'),'trial cut scenario tab')
    assert len(rows)==1120 and len(sides)==2240
    for tag,row in rows.items():
        i,cut,sc,tab,flag,arm=tag
        unit=160 if tab=='5' else 100
        if cut=='0':
            a=base['mass_'+arm if tab=='5' else 'S'+tab,i];mult=1 if tab=='5' else 100
            l,h=[float(a['replay_'+p])*mult for p in ('lower','upper')]
        elif tab=='5':
            a=m[i,cut,sc];l,h=[float(a[p+'_'+arm]) for p in ('lo','hi')]
        else:
            a=w[i,cut,sc,tab];l,h=[float(a[p+'04'])*100 for p in ('lower','upper')]
            assert a['pool_joint_exclude']==row['base_exclude']
        if cut!='0':assert a['target']==row['q'] and a['q_ce']==row['q_ce'] and a['q_tr']==row['q_tr']
        agree(l,row['base_lo'],tag);agree(h,row['base_hi'],tag)
        if flag=='as_released':
            assert abs(l-float(row['plain_lo']))<2e-7 and abs(h-float(row['plain_hi']))<2e-7
        else:
            other=rows[(i,cut,sc,tab,'as_released',arm)]
            for a in ('training_design','q','q_tr','q_ce','sig_tr','sig_ce','mc','label_sha'):assert row[a]==other[a]
        for side,coord in [('upper','hi'),('lower','lo')]:
            a=sides[tag+(side,)]
            assert int(a['n'])==9000 and int(a['m'])==(12000 if arm=='k2' else 24000)
            assert min(float(a['min_factor']),float(a['old_min']))>.049999 and a['label_sha']==row['label_sha']
            do=float(a['D']);mc=int(a['m']);N=int(a['n']);ns=int(a['sig_ce'])
            maxw=max(.15/ns,.85/(N-ns)) if ns else 1./N
            cap=min(float(a['old_D']),.95*mc/(float(a['cap_s'])-float(a['c_s'])),.95/maxw/(float(a['cap_q'])-float(a['c_q'])))
            agree(cap,do,'design cap')
            agree(math.log(2/float(a['alpha']))/do,a['log_penalty'],'log penalty')
            agree(sum(float(a[z]) for z in ['mean_s','mean_g','bend_s','bend_q','log_penalty','constant']),a['value'],tag)
            for src,dst in [('old_raw','plain'),('value','weighted')]:
                y=float(a[src])
                agree((min(1,y) if side=='upper' else max(0,-y))*unit,row[dst+'_'+coord],tag)
        for p in ('plain','weighted','base'):
            l,h=[float(row[p+'_'+q]) for q in ('lo','hi')]
            assert l<=h and (l<=float(row['truth'])<=h)==int(row[p+'_hit'])
            agree(h-l,row[p+'_width'],tag)
            agree(l-float(row['refhi']),row[p+'_margin'],tag)
            assert int(l>float(row['refhi']) or h<float(row['reflo']))==int(row[p+'_exclude'])
    controls=[];widths=[]
    for (cut,sc,tab,rule),v in sorted(group(t,'cut scenario table scale').items()):
        common=dict(cut=cut,scenario=sc,tab=tab,scale=rule,
            min_fraction=min(fld(v,'sig_ce'))/9000,max_fraction=max(fld(v,'sig_ce'))/9000,
            capped=total(v,'capped'),max_endpoint_move=max(fld(v,'largest_move')))
        if tab=='5':
            assert len(v)==40
            a,b=[[rows[str(i),cut,sc,tab,rule,k] for i in range(20)] for k in ('k1','k2')]
            assert all(u['q']==y['q'] and u['training_design']==y['training_design'] for u,y in zip(a,b))
            for field in ('plain','weighted'):
                m1,m2=avg(a,field+'_width'),avg(b,field+'_width')
                dist=[x-y for x,y in zip(fld(a,field+'_width'),fld(b,field+'_width'))]
                widths.append(dict(**common,rule=field,k1=m1,k2=m2,gain_pct=100*(1-m2/m1),
                    wins=sum(u>0 for u in dist),minimum=min(dist),hit1=total(a,field+'_hit'),hit2=total(b,field+'_hit')))
        else:
            assert len(v)==20
            controls.append(dict(**common,base=total(v,'base_exclude'),plain=total(v,'plain_exclude'),
                weighted=total(v,'weighted_exclude'),change=sum(x['plain_exclude']!=x['weighted_exclude'] for x in v),
                mean_plain=avg(v,'plain_width'),mean_weighted=avg(v,'weighted_width'),
                margin_plain=avg(v,'plain_margin'),margin_weighted=avg(v,'weighted_margin')))
    save('quota_mass',widths);save('quota_W',controls)

def s19():
    rows=read(dest/'S19_quota.csv')
    hist=only(read(ev/'07/S19_threeway.csv'),'dataset obs reg method')
    ids={(r['det'],r['mu'],r['trial']):r['alt'] for r in read(ev/'07/G4_splits.csv') if r['table']=='19'}
    assert len(only(rows,'det mu trial method'))==1800
    for r in rows:
        assert ids[r['det'],r['mu'],r['trial']]==r['target'] and int(r['W_fit'])+int(r['W_eval'])==900
        val=sum(float(r[k]) for k in ('constant','mean_s','mean_g','bend_s','bend_q','log_penalty'))
        agree(max(-val*float(r['scale']),0.),r['adjusted'],'S19 signed log sum')
        assert int(r['original'])==(float(r['lo_one_sided'])>float(r['ref']))
        assert int(r['adjusted_exclude'])==(float(r['adjusted'])>float(r['ref']))
    cases=[]
    for (d,mu,method),v in sorted(group(rows,'det mu method').items()):
        h=hist[d+'_mu'+mu,'mean_mSD','r4_excl',method]
        assert len(v)==100 and total(v,'original')==int(h['history_excl_1s'])
        cases.append(dict(det=d,mu=mu,method=method,original=total(v,'original'),weighted=total(v,'adjusted_exclude'),
            changed=sum(r['original']!=r['adjusted_exclude'] for r in v),min_share=min(fld(v,'W_eval'))/4500,
            max_share=max(fld(v,'W_eval'))/4500,mean_move=avg(v,'move'),max_move=max(fld(v,'move')),capped=total(v,'capped')))
    save('S19_quota_summary',cases)

def designs():
    pilot=read(ev/'07/rank40.csv')
    full=only([r for r in read(ev/'07/S19_threeway.csv') if r['reg']=='r1'],'dataset obs method')
    compare=[];order=[];detail=[]
    for tag in ('V9R4','V9R1','V9R3','S19R1'):
        points=[]
        for r in pilot:
            ds=r['det']+'_mu'+r['mu'];o=r['obs']
            if tag=='S19R1':
                if (ds,o,'full_12k') not in full:continue
                y=100*(1-float(full[ds,o,'full_12k']['w_mean'])/float(full[ds,o,'k1_24k']['w_mean']))
            else:y=float(r[tag[-2:].lower()+'_replay'])
            points.append(dict(det=r['det'],mu=int(r['mu']),obs=o,x=float(r['pilot_now']),y=y))
        for key in ('det mu','det obs','mu obs'):
            blocks=group(points,key);agree_count=0;count=0;best=0;nontrivial=0;hit=0;up=0
            for group_id,v in blocks.items():
                chosen=max(v,key=lambda r:r['x']);optimal=max(v,key=lambda r:r['y'])
                best+=int(chosen==optimal);g=0;c=0
                for a,b in itertools.combinations(v,2):
                    assert a['x']!=b['x'] and a['y']!=b['y']
                    ok=int((a['x']-b['x'])*(a['y']-b['y'])>0)
                    agree_count+=ok;count+=1;g+=ok;c+=1
                    if key=='det mu' and a['obs'].startswith('mean')==b['obs'].startswith('mean'):
                        hit+=ok;nontrivial+=1
                    if key=='det obs':up+=int((a['mu']-b['mu'])*(a['y']-b['y'])>0)
                label=lambda z: str(z[{'det mu':'obs','det obs':'mu','mu obs':'det'}[key]])
                detail.append(dict(dataset=tag,fixed=key,levels=' '.join(map(str,group_id)),pairs=c,correct=g,
                    selected=label(chosen),best=label(optimal),gain_selected=chosen['y'],gain_best=optimal['y']))
            order.append(dict(dataset=tag,fixed=key,groups=len(blocks),argmax=best,pairs=count,correct=agree_count,
                same_family_pairs=nontrivial,same_family_correct=hit,higher_mu_correct=up if key=='det obs' else ''))
    for version,metric in [('V10.1','history_w_mean'),('fb101e7','release_w_mean')]:
        for ds,o,method in sorted(full):
            if method!='k1_24k':continue
            a,b,c,e=[float(full[ds,o,method][metric]) for method in ('k1_24k','full_12k','pu_12k','pu_eqtot')]
            compare.append(dict(version=version,dataset=ds,obs=o,single=a,full=b,overlay=c,equal_cost=e,
                retain=100*(a-c)/(a-b),overlay_gain=100*(1-c/a),cost_matched_relative=100*(e/b-1),
                eq_win=int(e<b),overlay_beats_full=int(c<b),overlay_beats_single=int(c<a)))
    save('pilot_order',order);save('pilot_groups',detail);save('cost_comparison',compare)
    for (ver,),x in group(compare,'version').items():
        print(ver,len(x),total(x,'overlay_beats_single'),total(x,'eq_win'),avg(x,'cost_matched_relative'))

def projection():
    table=only(read(dest/'projection.csv'),'tilt mode grid fold')
    old=only(read(ev/'witness/confirmation/mass_comparison.csv'),'tilt mode')
    blocks=group(read(dest/'projection_drop_shard.csv'),'tilt mode')
    assert len(table)==48 and len(old)==len(blocks)==4
    for r in table.values():
        assert 0<=float(r['hist_tv'])<5.e-12
        for v in ('truth','reco'):
            if r['fold']=='all':
                agree(r[v],old[r['tilt'],r['mode']][v+'_GeV'],'unmatched transfer')
            agree(float(r[v+'_matched'])-float(r[v]),r[v+'_change'],'movement')
    by=group(read(dest/'projection_1GeV_cells.csv'),'tilt mode sign')
    for key in old:
        r=table[key+('mass_1','all')]
        d=blocks[key];assert len(d)==60 and set(fld(d,'omitted'))==set(range(60))
        for name in ('truth','reco','truth_matched','reco_matched','truth_change','reco_change','clipped_change'):
            agree(math.sqrt(59)*statistics.pstdev(fld(d,name)),r[name+'_se'],'delete shard')
        for orig,obs,left in [('sum_h','sum_wh','truth'),('sum_y','sum_wy_cross','reco'),('sum_y_clip','sum_wy_clip_cross','clipped_reco')]:
            new='clipped_matched' if orig=='sum_y_clip' else left+'_matched'
            values=[]
            for sign in ('1','-1'):
                sub=by[key+(sign,)]
                assert total(sub,'n')==179992
                denom=sum(fld(sub,'sum_w'))
                values.append((sum(fld(sub,obs))/denom,
                    sum(float(a[orig])*float(a['sum_w'])/int(a['n']) for a in sub)/denom))
            agree(values[0][0]-values[1][0],r[left],'original cross moment')
            agree(values[0][1]-values[1][1],r[new],'projected moment')
    print('Projected controls',len(table),'including leave-one-event-out, 240 shard omissions')

if __name__=='__main__':
    assert __debug__,'run without -O'
    attempts();quotas();designs();projection();s19()
