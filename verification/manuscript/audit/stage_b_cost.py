"""Join scheduler records to the original shard ranges, and separate cost estimands."""
from lab import *
import re,collections,math
d=out/'07'
a=load(code/'receipts'/'receipts.json')
tasks=read(d/'attempts.csv')
spec={s['cluster']:s for s in a['submissions']}
# Initial submission batch order is confirmed by the individual job event logs.
joins=collections.defaultdict(list);expanded=[]
for r in tasks:
    p=spec[int(r['cluster'])];sh=p['first']+int(r['process']);b=int(r['batch'])
    assert p['batch']==b and p['first']<=sh<=p['last']
    assert int(r['rolling'])==int(p['step']!=3765)
    row=dict(**r,shard=sh,submitted=p['stamp'],receipt=p['step'])
    joins[b,sh].append(row);expanded.append(row)
final=[]
for r in read(d/'shards.csv'):
    b,sh=int(r['batch']),int(r['shard'])
    rows=joins[b,sh];sr=[x for x in rows if int(x['success'])]
    assert len(sr)==1
    win=sr[0]
    final.append(dict(batch=b,shard=sh,tsv_sha256=r['tsv_sha'],cluster=win['cluster'],process=win['process'],submitted=win['submitted'],
         step=win['receipt'],success_cpu_s=win['remote_cpu_s'],additional_s=sum(int(x['remote_cpu_s']) for x in rows if not int(x['success'])),attempts=len(rows)))
assert len(joins)==len(final)==520 and len(expanded)==940 and sum(x['attempts']-1 for x in final)==420
table(d/'scheduler_crosswalk.csv',final)
u=sum(int(q['success_cpu_s']) for q in final);e=sum(q['additional_s'] for q in final)
emit(d/'scheduler_summary.json',dict(submitted=len(expanded),completed=len(final),resubmitted=sum(x['attempts']>1 for x in final),completed_remote_cpu_s=u,other_remote_cpu_s=e,total_remote_cpu_s=u+e))
print('scheduler CPU seconds',u,e,u+e)
# A1 worker repeated the generator and shower seeds by shard as below.
mb=old/'geant4_fullsim'/'condor_a1'
script=(mb/'mb_worker.sh').read_text()
assert all(s in script for s in ['410000 + SHARD * 1009 + 17','510000 + SHARD * 10007 + 31','130.0475 1.0'])
mbrows=[]
for j in range(40):
    f=mb/'logs'/f'mb_{j}.out'
    mm=re.findall(r'DONE minbias events=(\d+) sec=([\d.]+) sec_per_ev=([\d.]+)',f.read_text(errors='replace'))
    assert len(mm)==1 and int(mm[0][0])==500
    mbrows.append(dict(shard=j,gen=410017+j*1009,shower_base=510031+j*10007,n=500,sec=float(mm[0][1]),shard_sha=sha(f),script_sha=sha(mb/'mb_worker.sh'),C_HCAL=130.0475))
table(d/'minbias.csv',mbrows);mbs=sum(r['sec'] for r in mbrows)
t=load(d/'stageB_timing.json')
q=data('v10_selective_resimulation')['cb_timing_benchmark']
bench=a['steps']['4213']['output']
h0=float(re.search(r'MEAN_SEC=([\d.]+)',bench[0])[1])
B={int(mu):(float(v),float(sd)) for mu,v,sd in (re.match(r'BENCH_CB_MU=(\d+) MEAN_MS=([\d.]+) SD_MS=([\d.]+)',z).groups() for z in bench[1:])}
assert len(B)==4 and abs(h0-q['hard_scatter_g4_sec_microbench_mean'])<.00051
H=t['exact_g4_s']['mean'];G=t['generation_ms']['mean']/1000
assert abs(H-q['hard_scatter_g4_sec_stageB_mean'])<.000051
assert abs(G*1000-q['pythia8_gen_ms_per_event'])<.0051
views=[]
for mu,(avg,sd) in B.items():
    v=q['by_mu'][str(mu)]
    views.append(dict(mu=mu,n_hard=10,reps=200,isolated_Cs_s=h0,stageB_Cs_s=H,Cg_ms=1000*G,Cb_ms=avg,Cb_SD_ms=sd,
          archive_Cb_ms=v['cb_ms_mean'],diff_ms=avg-v['cb_ms_mean'],budget_cost_ratio=avg/(1000*H)))
    assert abs(avg-v['cb_ms_mean'])<=.00501 and abs(sd-v['cb_ms_sd'])<=.00501
table(d/'microbench.csv',views)
costs=[]
for mu in (40,140,200):
    cb=B[mu][0]/1000
    def eq(h,b,g):return int(12000*(2*h+2*b+g)/(h+2*b+g))
    hp=q['hard_scatter_g4_sec_stageB_mean'];bp=q['by_mu'][str(mu)]['cb_ms_mean']/1000;gp=q['pythia8_gen_ms_per_event']/1000
    oldb=q['by_mu'][str(mu)]
    for arm,m,Hn,Vn in [('single',24000,1,1),('full',12000,2,2),('pu12',12000,1,2),('pu_eqcpu',eq(hp,bp,0),1,2),('pu_eqtot',eq(hp,bp,gp),1,2),('pu24',24000,1,2),('production_eqcpu',oldb['equal_cpu_m_pu_det_only'],1,2),('production_eqtot',oldb['equal_cpu_m_pu_incl_py8'],1,2)]:
        for basis,factor in [('preselected',1),('yield_adjusted',32000/26497)]:
            raw=math.ceil(m*factor);p=math.ceil(2000*factor)
            det=raw*(H*Hn+cb*Vn)/3600
            gen=raw*G/3600
            pilot=p*(G+2*H+4*cb)/3600
            costs.append(dict(mu=mu,method=arm,basis=basis,n=m,n_recompute_full_precision=eq(H,cb,0 if arm.endswith('_eqcpu') else G) if '_eq' in arm else m,raw=raw,
                hard=Hn*raw,views=Vn*raw,det_h=det,gen_h=gen,marginal_h=det+gen,pilot_raw=p,pilot_h=pilot,with_pilot_h=det+gen+pilot,
                hard_with_pilot=Hn*raw+2*p,views_with_pilot=Vn*raw+4*p,mb_simulation_h=mbs/3600,with_pilot_and_library_sim_h=det+gen+pilot+mbs/3600))
table(d/'cost_both_versions.csv',costs)
for x in costs:
    if x['mu']==200 and x['basis']=='preselected':print(x['method'],x['n'],*[round(x[k],4) for k in ('marginal_h','with_pilot_h','hard_with_pilot','mb_simulation_h')])
print('base library 20k per worker',mbs)
