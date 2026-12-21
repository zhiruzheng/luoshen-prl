from pathlib import Path
import hashlib,json
w=Path(__file__).resolve().parent
import os
repo=Path(os.environ['LS_SHIP'])
def plan():
    lines=[]
    for i in range(100,132):
        for tag,n,shards in [('sim',3000,12),('null',3030,4),('back',3430,3),('sig',1830,1)]:
            for j in range(shards):
                l=len(lines)+1
                lines.append(f'c{i}_{tag}_{j:02} {"zw" if tag=="sig" else "monash"} {n} {73100000+l} {74100000+l} 210 window {75100000+l if tag=="sim" else 0} confirm32')
    return lines
if __name__=='__main__':
    a=plan()
    old={int(l.split()[i]) for f in [*(repo/'verification/evidence/plans').glob('*.jobs'),*(repo/'followup/w').glob('*.jobs')] for l in f.read_text().splitlines() if len(l.split())==9 for i in (3,4,7) if l.split()[i].isdigit()}
    ids=[int(l.split()[i]) for l in a for i in (3,4,7) if l.split()[i]!='0']
    assert len(ids)==len(set(ids)) and not old.intersection(ids)
    out=w/'confirmation32.jobs'
    raw=('\n'.join(a)+'\n').encode()
    if out.exists():assert raw==out.read_bytes()
    else:out.write_bytes(raw)
    print(len(a),len(ids),hashlib.sha256(raw).hexdigest())
