"""Conservative matching of serialized feature matches, without assuming year-old records are identical."""
from lab import *
import gzip,collections
d=out/'07'
def main():
    with gzip.open(d/'row_lineage.csv.gz','rt') as f:
        original=collections.defaultdict(list)
        for z in csv.DictReader(f):
            k=int(z['batch'])
            if k!=2:original[k,int(z['shard'])].append((int(z['ev_id']),z['truth_descriptor_sha256'],int(z['cache_row'])>=0))
    err=collections.defaultdict(list)
    for z in read(d/'regen_nonidentical.csv'):
        if abs(float(z.get('g_m') or 0))>1:err[int(z['batch']),int(z['shard'])].append(int(z['event']))
    rows=[];tails=[];freq=collections.Counter()
    for (k,j),oldseq in sorted(original.items()):
        n=len(oldseq)
        with gzip.open(d/'truth_replay'/f'b{k}_{j:03}.tsv.gz','rt') as f:
            next(f)
            newseq=[digest(np.array(row[2:16],dtype='f4'),'<f4') for row in csv.reader(f,delimiter='\t')]
        oo=[z[1] for z in oldseq];assert len(newseq)==len(oo) and [z[0] for z in oldseq]==list(range(n))
        count1,count2=collections.Counter(oo),collections.Counter(newseq)
        lookup={k0:i for i,k0 in enumerate(newseq) if count2[k0]==1}
        jumps=collections.Counter()
        same=sum(int(x==y) for x,y in zip(oo,newseq))
        shifted_fid=0
        for i,x,fid in oldseq:
            if count1[x]!=1 or x not in lookup:continue
            g=lookup[x]-i
            if g:
                jumps[g]+=1;freq[g]+=1;shifted_fid+=int(fid)
        z=sorted(err[k,j])
        row=dict(batch=k,shard=j,n=n,exact_descriptor_ordinal=same,extra_unique_off_ordinal=sum(jumps.values()),
             displaced_in_selection=shifted_fid,n_large=len(z),first_gt1=z[0] if z else None,last_gt1=z[-1] if z else None,
             common_offset=jumps.most_common(1)[0][0] if jumps else 0,offset_matches=jumps.most_common(1)[0][1] if jumps else 0)
        rows.append(row)
        for i in range(10):tails.append(dict(batch=k,shard=j,decile=i,n=n//10,gt1=sum(v*10//n==i for v in z)))
    table(d/'truth_alignment.csv',rows)
    tab=[]
    for i in range(10):
        g=[r for r in tails if r['decile']==i]
        tab.append(dict(decile=i,n=sum(a['n'] for a in g),gt1=sum(a['gt1'] for a in g)))
    table(d/'order_deciles.csv',tab)
    report=dict(shards=len(rows),n_gt1=sum(x['n_large'] for x in rows),n_shards_gt1=sum(x['n_large']>0 for x in rows),
            exact_float32_ordinal=sum(x['exact_descriptor_ordinal'] for x in rows),extra_definite_feature_shifts=sum(freq.values()),offset_histogram=dict(freq),
            n_shards_with_some_offset=sum(x['extra_unique_off_ordinal']>0 for x in rows),n_shifted_retained=sum(x['displaced_in_selection'] for x in rows))
    emit(d/'alignment_summary.json',report)
    print(report);print(tab)
if __name__=='__main__':main()
