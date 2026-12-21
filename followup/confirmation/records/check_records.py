"""Offline audit of the derived trial records with Python 3.10+ and NumPy."""
import hashlib, json, os, sys, subprocess
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError("Use Python without -O")
sys.dont_write_bytecode=True
os.environ["LS_SHIP"]=str(here/"parent")
from audit import read,eq,p0check,wcheck
def mask(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
def widths(t):
    t=sorted(t,key=lambda r:int(r["trial"]))
    assert [int(r["trial"]) for r in t]==list(range(20))
    return np.array([float(r["hi"])-float(r["lo"]) for r in t])
def check():
    for item in (here.parent/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,key=item.split('  ',1)
        assert hashlib.sha256((here.parent/key).read_bytes()).hexdigest()==h,key
    print("File hashes match.",flush=True)
    p0check()
    wcheck()
    subprocess.run([sys.executable,'-B',str(here/'test_followup.py')],check=True)
    d=here/'detector/evidence/06/native/tier_8'
    jobs=read(d/'job_ledger.csv')
    assert len(jobs)==len(set(row['hepmc'] for row in jobs))==640
    assert sum(int(row['calls']) for row in jobs)==46000
    eq(sum(float(row['seconds']) for row in jobs)/3600,json.loads((d/'verification.json').read_bytes())['total_cpu_h'])
    nav=json.loads((d/'navigation.json').read_bytes())
    assert nav['fatal']==0 and nav['placement_ok']==76800 and nav['nav1002']==nav['parsed']==7222
    r=read(d/'widths.csv'); calo=read(d/'calo/widths.csv'); q=read(d/'corrected_widths.csv')
    assert len(r)==2160 and len(calo)==480 and len(q)==80
    for t in r+q+calo:
        eq(float(t['hi'])-float(t['lo']),t['width'])
        if 'reference' in t: eq(int(float(t['lo'])<=float(t['reference'])<=float(t['hi'])),t['hit'])
    draws=read(d/'cluster_draws.csv')
    b=[t for t in draws if int(t['rep'])>0]
    assert len(draws)==660 and len(b)==600 and len(mask(draws,rep=0))==60
    for i in range(3):
        sel=mask(r,model=i,target=i,obs='mean_mSD')
        single,full,pile=[widths(mask(sel,method=name)) for name in ('k1_24k','full_12k','pu_12k')]
        matched=widths(mask(q,model=i,obs='mean_mSD'))
        f=(single.mean()-pile.mean())/(single.mean()-full.mean())
        v,=mask(read(d/'verified_summary.csv'),model=i,view='PF',obs='mean_mSD')
        for k,a in zip(['single','full','overlay','retained_pct'],[single.mean(),full.mean(),pile.mean(),f*100]):eq(v[k],a)
        e,=mask(read(d/'corrected_cost_summary.csv'),model=i)
        eq(e['mean'],matched.mean());eq(e['wins'],np.sum(matched<full));eq(e['n'],23224)
        for base in mask(draws,model=i,rep=0):
            for name,arr in zip(('single','full','overlay'),(single,full,pile)):
                eq(base[name],arr[int(base['split'])])
        refits=mask(b,model=i)
        assert len({(t['split'],t['rep']) for t in refits})==len(refits)==200
        for t in refits:
            for k in ('single','full','overlay'):eq(float(t[k+'_hi'])-float(t[k+'_lo']),t[k])
            eq((float(t['single'])-float(t['overlay']))/(float(t['single'])-float(t['full'])),t['ratio'])
        lo,hi=np.quantile([float(t['ratio']) for t in refits],[.025,.975])*100
        stats,=mask(read(d/'cluster_summary.csv'),model=i,design='refit')
        eq(lo/100,stats['ratio_0.025']);eq(hi/100,stats['ratio_0.975'])
        eq(sum(float(t['overlay_gain']) for t in refits)/sum(float(t['full_gain']) for t in refits),stats['retention'])
        print(f'PF {i} widths {single.mean():.3f}/{full.mean():.3f}/{pile.mean():.3f}, retained {100*f:.2f}%, refit range {lo:.1f} to {hi:.1f}%, matched {matched.mean():.3f}, ratios {pile.mean()/full.mean():.3f} and {matched.mean()/full.mean():.3f}')
    print("Derived tables verified. No event simulation was run.")
if __name__=="__main__": check()
