"""Parameterize the original feature-digest audit with explicit HepMC MEV units."""
from pathlib import Path
import os,sys,inspect
def rerun():
    import regen_truth as q
    lines=inspect.getsource(q.run)
    lines=lines.replace("BASE/'generator'","TOP/'compute/bin/monash_mev'")
    lines=lines.replace(",gseed,'in.hepmc','default','default','truth.txt'",",gseed,'in.hepmc'")
    start=lines.index('        audit=next')
    stop=lines.index('        z=execute',start)
    lines=lines[:start]+"""        audit=['MEV',gen]
        with (td/'in.hepmc').open('rb') as fp:assert next(line for line in fp if line.startswith(b'U ')).strip()==b'U MEV MM'
"""+lines[stop:]
    lines=lines.replace("generator_truth=sha(td/'truth.txt')","generator_truth=None")
    assert 'truth.txt' not in lines
    d=q.TOP/'evidence'/'07'/'explicit_mev'/'truth_replay'
    d.mkdir(parents=True,exist_ok=True)
    ns=dict(q.__dict__,dest=d,__file__=__file__)
    exec(lines,ns)
    with q.inputs.open() as f:rows=[r for r in q.csv.DictReader(f) if int(r['batch'])!=2]
    rows=sorted(rows,key=lambda r:(int(r['shard']),int(r['batch'])))
    with q.concurrent.futures.ThreadPoolExecutor(int(sys.argv[1])) as executor:
        for j,r in enumerate(executor.map(ns['run'],rows)):
            if j<4 or (j+1)%20==0:print(j+1,r,flush=True)
    print('all tallied',flush=True)
def compare():
    import verify_truth as vt
    of=vt.dest/'explicit_mev'
    h=dict(vt.__dict__,dest=of)
    text=inspect.getsource(vt.verify).replace("read(dest/'shards.csv')","read(dest.parent/'shards.csv')")
    exec(text,h);h['verify']()
    d=vt.dest
    a,b=[vt.read(x/'regen_shards.csv') for x in [d,of]]
    assert len(a)==len(b)==420
    prev={};after={};rows=[]
    for obj,v in [(d,prev),(of,after)]:
        for r in vt.read(obj/'regen_nonidentical.csv'):
            y=(r['batch'],r['shard'],r['event']);v[y]=float(r.get('g_m') or 0)
    for x,z in zip(a,b):
        assert (x['batch'],x['shard'],x['seed'])==(z['batch'],z['shard'],z['seed'])
        rows.append(dict(batch=x['batch'],shard=x['shard'],default_exact=x['exact'],explicit_exact=z['exact'],
                         change=int(z['exact'])-int(x['exact']),change_selection_delta=int(z['selection_changes'])-int(x['selection_changes'])))
    vt.table(of/'unit_check.csv',rows)
    s=dict(n_default=52000-len(prev),n_explicit=52000-len(after),recovered=len(set(prev)-set(after)),new_differences=len(set(after)-set(prev)),
           gt1_default=sum(abs(x)>1 for x in prev.values()),gt1_explicit=sum(abs(x)>1 for x in after.values()),
           gt1_disagreement=len({k for k,v in prev.items() if abs(v)>1}^{k for k,v in after.items() if abs(v)>1}))
    vt.emit(of/'unit_summary.json',s);print(s)
if __name__=='__main__':
    if sys.argv[1]=='compare':compare()
    else:rerun()
