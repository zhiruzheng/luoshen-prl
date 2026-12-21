"""Public check: no private event files or simulation packages required."""
from pathlib import Path
import sys, subprocess, hashlib, csv, json, math
import numpy as np
root=Path(__file__).resolve().parent
repo=root.parents[1]
def load(f):
    with f.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def check():
    if not __debug__:raise RuntimeError("Assertions required.")
    seen=set()
    for l in (root/'SHA256SUMS').read_text().splitlines():
        h,key=l.split('  ',1)
        path=(root/key).resolve()
        assert root in path.parents and key not in seen and hashlib.sha256(path.read_bytes()).hexdigest()==h
        seen.add(key)
    print(len(seen),'hashes matched',flush=True)
    for script in ['report.py','lineage.py','test_report.py','stability.py']:
        subprocess.run([sys.executable,'-B',str(root/script)],cwd=repo,check=True)
    results=root/'results'
    archived=load(repo/'verification/evidence/03/blocks/W_trials.csv')
    old={(r['cut'],r['tab'],r['scenario'],r['trial']):r for r in archived}
    checks=load(results/'s10_pre_quota_checks.csv')
    assert len(checks)==80
    for v in checks:
        a=old[v['cut'],'10',v['scenario'],v['trial']]
        for key in ('k1','fl_sp'):
            assert abs(float(v[key+'_width'])-float(a['width_'+key]))<1e-9
    diag=load(results/'driver_checks.csv')
    assert len(diag)==8
    rows={(q['pool'],q['score'],q['trial']):q for q in load(results/'extra.csv')}
    assert len(rows)==80
    for q in diag:
        a=rows[q['pool'],q['score'],q['trial']]
        for k in ('lo','hi','ref'):assert abs(float(a[k])-float(q[k]))<1e-9
    for study in ('matched','power'):
        df=load(results/(study+'_rows.csv'))
        for c in ('180','210'):
            for t in ('7','10'):
                for arm in ('k1','k2','split_flci'):
                    cohort=[q for q in df if q['score']==t and q['cut']==c and q['method']==arm]
                    assert len(set(q['sim_train'] for q in cohort))==20
                    assert len(set(q['sim_eval'] for q in cohort))==20
                    for q in cohort:
                        src=old[c,t,('ZW'+c if q['hypothesis']=='injected' else 'sameBG'),q['trial']]
                        k='k2' if arm=='k2' else 'k1'
                        assert q['sim_train']==src[k+'_tr'] and q['sim_eval']==src[k+'_ce']
    print('All original-driver checks and matched MC splits agree.')
if __name__=='__main__':check()
