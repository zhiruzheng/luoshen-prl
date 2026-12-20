"""Separate point fits from coordinate boxes on the historical and matched spectra."""
from lab import *
import baseline_data as D
from refit_tuned import variants
import collections
from scipy.stats import t as student
d=out/'04'
D.initialize()
T=D.T['regimes'][cases[3]]['trials']
R1=np.asarray(D.T['regimes'][cases[0]]['trials'][0]['theta_true'])[:10]
bins=np.array(D.T['meta']['bin_edges'])
centers=(bins[:-1]+bins[1:])/2
rows=[];bounds=[];fits=[];archive=[];drawids=[];fit_bins=[]
def w1(x,y):
    assert len(x)==len(y)==10
    a=x/x.sum();b=y/y.sum()
    return np.sum(np.abs(np.cumsum(a-b)[:-1])*np.diff(centers))
def bootstrap(point,boots):
    p=np.asarray(point)[:10]
    b=np.array(boots)[:,:10]
    se=b.std(0,ddof=1)
    quantile=np.quantile(np.max(abs(b-b.mean(0))/np.maximum(se,1.e-8),axis=1),.95)
    coef=max(quantile,student.ppf(1-.05/20,len(b)-1))
    return p-coef*se,p+coef*se,se,coef
def point(meta,title,k,x,explain=''):
    v=np.asarray(x)[:10];assert np.isfinite(v).all() and abs(v.sum()-1)<1e-6
    e=np.abs(np.cumsum(v/v.sum()-truth/truth.sum())[:-1])
    assert abs(e@np.diff(centers)-w1(v,truth))<1.e-9
    for i in range(10):
        fit_bins.append(dict(**meta,method=title,inputs=k,bin=i,lower=bins[i],upper=bins[i+1] if i<9 else None,
            surrogate_center=centers[i],point=v[i],target=truth[i],pure_R1=R1[i],sample=draw[i],
            center_distance_term=e[i]*(centers[i+1]-centers[i]) if i<9 else 0.,
            left_distance_term=e[i]*(bins[i+1]-bins[i]) if i<9 else 0.))
    fits.append(dict(**meta,method=title,inputs=k,w1_target_GeV=w1(v,truth),w1_R1_GeV=w1(v,R1),w1_draw_GeV=w1(v,draw),
             l1_target_pp=100*abs(v-truth).sum(),bias_peak_pp=100*(v[7]-truth[7]),point_procedure=explain,
             left_weighted_target=e@np.diff(bins)[:-1]))
def band(meta,title,k,l,h,source,draws,**others):
    lo,hi=np.asarray(l)[:10],np.asarray(h)[:10]
    assert np.all(np.isfinite(lo+hi)) and np.all(lo<=hi)
    target=(lo<=truth)&(truth<=hi);null=(lo<=R1)&(R1<=hi);sample=(lo<=draw)&(draw<=hi)
    vals=dict(**meta,method=title,inputs=k,assumptions=source,independent_refits=draws,
        mean_bin_width_pp=100*(hi-lo).mean(),max_width_pp=100*(hi-lo).max(),
        sim_target=int(all(target)),sim_R1=int(all(null)),sim_draw=int(all(sample)),target_bins=sum(target),R1_bins=sum(null),**others)
    rows.append(vals)
    for i in range(10):
        bounds.append(dict(**meta,method=title,inputs=k,index=i,edge_low=bins[i],edge_high=bins[i+1] if i<9 else None,lo=lo[i],hi=hi[i],
             target=truth[i],R1=R1[i],sample=draw[i],width_pp=100*(hi[i]-lo[i])))
def combine(report,records,keys,stats):
    block=collections.defaultdict(list)
    for r in records:block[tuple(r[k] for k in keys)].append(r)
    z=[]
    for key,items in block.items():
        assert sorted(x['trial'] for x in items)==list(range(5)),key
        row=dict(zip(keys,key));row['trials']=len(items)
        for name,fn in stats.items():row[name]=fn([x[name] for x in items])
        z.append(row)
    table(d/report,z)
def main(main_only=False,unpaired=False):
    global truth,draw
    v7=data('v7_prl_polish')['block_c_tuned_omnifold']['r4_variants']
    for label in ['S4','S14']+(['S14P'] if 'complete' in sys.argv else []):
        for i in range(5):
            x,y,y2,q,ref,ids=D.grab(label,i)
            mc=np.random.default_rng(ids['sim_seed']).permutation(len(D.N['X']))[:32000]
            assert np.array_equal(D.N['X'][mc],x) and digest(mc)==ids['mc']
            truth=D.target_vectors(ref)[:,:10].mean(0)
            if label=='S4':
                _,_,ix=pick(cases[3],i,D.N,D.primary)
                draw=D.target_vectors(D.primary['X'][ix])[:,:10].mean(0)
            else:draw=truth.copy()
            meta=dict(protocol=label,trial=i)
            m=load(d/'main'/f'{label}_{i}_20.json')
            assert all(m[k]==v for k,v in ids.items())
            np.testing.assert_allclose(truth,m['truth'][:10],rtol=0,atol=1e-12)
            drawids.append(dict(ids,first16=digest(mc[:16000]),truth=digest(truth,'<f8'),R1=digest(R1,'<f8'),
                 draw=digest(draw,'<f8'),nominal_boot=m['MC_bootstrap_digest'],target_boot=m['data_bootstrap_digest']))
            if label=='S4':
                a=T[i]
                point(meta,'archive_OF','32k x 1',a['of_pt'])
                point(meta,'archive_IBU','32k x 1',a['ibu_pt10'])
                point(meta,'archive_MM','16k x 2',a['mm_pt'])
                band(meta,'archive_OF','32k x 1',a['of_lo_sim'],a['of_hi_sim'],'trial-0 SE floor and five-trial scatter',20 if i==0 else 0)
                band(meta,'archive_IBU','32k x 1',a['ibu_lo_sim10'],a['ibu_hi_sim10'],'data and MC Poisson',100)
                band(meta,'archive_KL','16k x 2',a['LQM_W2_k2']['lo_sim'],a['LQM_W2_k2']['hi_sim'],'empirical KL 0.0979',0)
            point(meta,'single_MM','32k x 1',m['single']);point(meta,'paired_MM','16k x 2',m['paired'])
            point(meta,'OF_legacy_shape','32k x 1',m['original_shape_point'],'network batched as in the archive')
            for r in [.0979,.08]:
                for n in [32000,16000]:
                    a=load(d/'bands'/f'{label}_{i}_{n}_{r}.json')
                    assert all(a[k]==v for k,v in ids.items()) and a['actual_k1_order']==digest(mc[:n])
                    for k,v in a['record'].items():
                        if k!='Archival_k1' and n!=32000:continue
                        if k=='L2_W1_k2' and r!=.0979:continue
                        title='L2_0.465' if k=='L2_W1_k2' else f'KL_{r}'
                        lab=(str(n//1000)+'k x 1') if k=='Archival_k1' else '16k x 2'
                        assumption={'L2_0.465':'empirical chi-square norm 0.465','KL_0.0979':'target-derived KL 0.0979','KL_0.08':'fixed KL 0.08'}[title]
                        band(meta,title,lab,v['lo'],v['hi'],assumption+' with zero transport',0)
            arms=[('32k x 1',m)]
            if not main_only:
                sy=load(d/'generator'/f'{label}_{i}.json')
                assert sy['obs']==ids['obs']
                for views in ([] if unpaired else [1,2]):
                    obj=load(d/'grouped'/f'{label}_{i}_{views}.json')
                    assert obj['actual_order']==digest(mc[:16000]) and obj['obs']==ids['obs']
                    arms.append((f'16k x {views}',obj))
            for shape,obj in arms:
                of=obj['of'];ib=obj['ib']
                lo,hi,se,coef=bootstrap(of['pt'],obj['draws'][1:])
                np.testing.assert_allclose(lo,of['lo_sim'],rtol=0,atol=1e-11)
                np.testing.assert_allclose(hi,of['hi_sim'],rtol=0,atol=1e-11)
                point(meta,'OF_refit',shape,of['pt'],'point and boots trained together in native chunks')
                point(meta,'IBU_refit',shape,ib['pt10'])
                label_boot='Poisson, both draws clustered by truth event' if shape=='16k x 2' else 'Poisson, data and MC'
                band(meta,'OF_refit',shape,lo,hi,label_boot,20)
                if shape=='32k x 1':
                    center=np.asarray(m['original_shape_point'])[:10]
                    band(meta,'OF_fixed_point_refit_SE',shape,center-coef*se,center+coef*se,label_boot+' original center with trial-specific SE',20)
                band(meta,'IBU_refit',shape,ib['lo_sim10'],ib['hi_sim10'],label_boot,100)
                if not main_only:
                    hw=(np.abs(np.asarray(sy['hw'])-np.asarray(sy['nominal'])))[:10]
                    for title,extra in [('HW',hw),('max',np.array(sy['delta'])[:10]),('2max',2*np.array(sy['delta'])[:10])]:
                        half=coef*np.hypot(se,extra);p=np.array(of['pt'])[:10]
                        band(meta,'OF_stat_plus_'+title,shape,p-half,p+half,label_boot+' plus auxiliary generator variation in quadrature, no JES',20)
            if not main_only:
                for v in variants:
                    a=[load(d/'tuned'/f'{label}_{v}_{i}_{b}.json') for b in range(-1,15)]
                    assert all(c['mc']==ids['mc'] and c['obs']==ids['obs'] and c['boot']==j-1 for j,c in enumerate(a))
                    assert len(set(c['fit_seed'] for c in a))==16 and len(set(c['mc_poisson'] for c in a[1:]))==15
                    p=np.asarray(a[0]['point']);boots=np.array([c['point'] for c in a[1:]])
                    np.testing.assert_allclose(a[0]['truth'][:10],truth,rtol=0,atol=1.e-12)
                    lo,hi,se,coef=bootstrap(p,boots)
                    point(meta,v,'32k x 1',p)
                    band(meta,v,'32k x 1',lo,hi,'Poisson, data and MC, V7 fit seed schedule',15)
                    if label=='S14' and i==0:
                        h=v7[v].get('boot20_trial0')
                        err=p[:9]-truth[:9]
                        chi=float(err@np.linalg.solve(np.cov(boots[:,:9],rowvar=False)+1.e-10*np.eye(9),err))
                        archive.append(dict(variant=v,legacy_n=15 if h is not None else 0,refit_n=15,**(h or {}),
                            new_hits=rows[-1]['target_bins'],new_cover=rows[-1]['sim_target'],new_chi=chi,new_se=boots[:,11].std(ddof=1)))
    title='complete_' if 'complete' in sys.argv else 'early_' if main_only else 'unpaired_' if unpaired else ''
    table(d/(title+'fit_records.csv'),fits);table(d/(title+'box_records.csv'),rows);table(d/(title+'per_bin.csv'),bounds)
    table(d/(title+'fit_bins.csv'),fit_bins)
    table(d/(title+'matched_ids.csv'),drawids)
    keys=['protocol','method','inputs']
    combine(title+'fit_summary.csv',fits,keys,{k:np.mean for k in ('w1_target_GeV','w1_R1_GeV','w1_draw_GeV','l1_target_pp','bias_peak_pp')})
    combine(title+'box_summary.csv',rows,keys+['assumptions'],dict(independent_refits=sum,mean_bin_width_pp=np.mean,max_width_pp=max,
        sim_target=sum,sim_R1=sum,sim_draw=sum,target_bins=np.mean,R1_bins=np.mean))
    if not main_only:
        for r in archive:
            v=r['variant'];p=[z['w1_target_GeV'] for z in fits if z['method']==v and z['protocol']=='S14']
            r.update(old_w1=v7[v]['W1_mean'],new_w1=np.mean(p),change_w1=np.mean(p)-v7[v]['W1_mean'])
        table(d/'S14_legacy_check.csv',archive)
    print('fits',len(fits),'bands',len(rows),'bins',len(bounds))
if __name__=='__main__':main('quick' in sys.argv,'unpaired' in sys.argv)
