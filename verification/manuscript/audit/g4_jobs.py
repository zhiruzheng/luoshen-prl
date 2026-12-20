"""Fixed nested disjoint truth samples, frozen before the independent G4 simulation."""
from lab import *
def jobs():
    rows=[];j=0
    # Every 1/8 adds 250 pilot, 1,500 primary paired, 1,500 extra single and 750 pseudo-data.
    for rep in range(8):
        for b in range(5):
            for k in range(16):
                arm='pilot' if k==0 else 'double' if k<=6 else 'single' if k<=12 else 'data'
                rows.append(dict(i=j,unit=rep,arm=arm,name=f'{arm}_{j:04d}',gen=44000001+j,
                     shower=88000001+j*10007,generate=100,keep=50,draws=2 if arm in ['pilot','double'] else 1))
                j+=1
    assert len(rows)==640 and len(set(int(r[k]) for r in rows for k in ['gen','shower']))==1280
    assert sum(r['keep']*r['draws'] for r in rows)==46000
    return rows
if __name__=='__main__':
    from stage_b_evidence import splitmix,seeds
    rows=jobs()
    stream=set();pairs=set();full=set()
    def check(n):
        if n in stream:raise ValueError('reused key')
        stream.add(n)
    for r in rows:
        b=r['shower']
        for i in range(r['generate']):
            for j in range(1,r['draws']+1):
                w1,w2,h=seeds(b,2*i+j)
                assert (w1,w2) not in pairs;pairs.add((w1,w2));check(h)
                check(splitmix(b^splitmix((i<<24)^(0x41<<12)^j)))
                for m in ([0,40,140,200] if r['arm']=='pilot' else [200]):
                    for tag in [0x50+m,0x180+m]:
                        check(splitmix(b^splitmix((i<<24)^(tag<<12)^j)))
            if r['arm']=='single':
                for tag in [0x50+200,0x180+200]:
                    check(splitmix(b^splitmix((i<<24)^(tag<<12)^2)))
    print('planned pairs incl unused generator rows',len(pairs),'distinct streams',len(stream))
    table(out/'plans'/'g4_occupancy.csv',rows)
    emit(out/'plans'/'g4_occupancy_aux.json',dict(hash=sha(out/'plans'/'g4_occupancy.csv'),tuples_incl_unselected=len(pairs),streams_incl_unselected=len(stream)))
