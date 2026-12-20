"""Standard-library verifier for the reconstructed 36 rows, including the literal-count regression."""
from pathlib import Path
import csv,json,math,statistics,sys
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent/'src'))
from coverage_ledger import count_hits
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(p):
    cases=('R1_Real_Closure','R2_Real_A14','R3_Real_Herwig7','R4_Real_BoostedW_BSM','R5_Real_Herwig7_JES25','R5_strict_P0_to_P_CRN')
    a=read(p/'paired_direct.csv')
    b=read(p/'external_replay.csv')
    old=read(p/'archived_widths.csv')
    assert len(old)==36 and len(a)==240 and len(b)==360
    for dataset in (a,b):
        for d in dataset:
            for k in ['truth','hi','lo','width']:d[k]=float(d[k])
            d['trial']=int(d['trial'])
    summary=[]
    for c in cases:
        for name,methods in [('S5',['k1','k2']),('S6',['k2','flci_split','flci_nosplit','obu_coarse'])]:
            for method in methods:
                group=[x for x in (a if method.startswith('k') else b) if x['case']==c and x['method']==method]
                arch=[x for x in old if x['table']==name and x['case']==c and x['method']==method]
                assert len(arch)==1
                width=statistics.fmean(x['width'] for x in group);assert abs(float(arch[0]['archived_width'])-width)<1e-6
                hits=count_hits(group)
                assert all(d['truth']==group[0]['truth'] for d in group)
                assert sum(int(d.get('native_hit',d.get('hit'))) for d in group)==hits
                miss=None
                if name=='S6' and method=='k2':
                    altered=[dict(x) for x in group]
                    altered[0]['truth']=altered[0]['hi']+1
                    miss=count_hits(altered)
                    assert hits==20 and miss==19
                summary.append(dict(table=name,case=c,method=method,n=len(group),truth=group[0]['truth'],hits=hits,miss_test=miss,
                         mean_width=width,archive_width=float(arch[0]['archived_width']),original_endpoints='not recovered'))
    print('recomputed',len(summary),'table rows from',len(a)+len(b),'unique intervals')
    for s in summary:
        if s['table']=='S6' and s['method']=='k2':print(s['case'],f"truth={s['truth']:.8f}",f"hits={s['hits']}/20 after_deliberate_miss={s['miss_test']}/20")
    target=p/'verified_S56.csv'
    if target.exists():
        prior=read(target)
        assert len(prior)==len(summary),'row count in released comparison ledger'
        for r,v in zip(prior,summary):
            assert set(r)==set(v)
            for k,value in v.items():
                if isinstance(value,float):
                    assert math.isclose(value,float(r[k]),abs_tol=1.e-12,rel_tol=1.e-13),(k,r[k],value)
                else:assert r[k]==('' if value is None else str(value)),(k,r[k],value)
    else:
        with target.open('x',encoding='utf8',newline='') as fd:
            w=csv.DictWriter(fd,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    return summary
if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else SRC.parent.parent/'evidence'/'01')
