from common import *
def angles(w):
 d=pool(w)
 if w=='hard':return d,np.zeros(6000,dtype=bool),np.ones(6000,dtype=bool)
 a=BASE/'axes'
 q=np.concatenate([np.loadtxt(a/f'{w}_{i:02d}.txt') for i in range(4)])
 assert all((a/f'{w}_{i:02d}.done').exists() for i in range(4))
 for i in range(4):
  assert sha(a/f'{w}_{i:02d}.side')==sha(BASE/f'regen/{w}_{i:02d}/truth.txt')
 good=np.isfinite(q).all(1);old=d['meta'][:,10:]
 known=np.isfinite(old).all(1)
 def dist(x,y):return np.hypot(x[:,0]-y[:,0],(x[:,1]-y[:,1]+np.pi)%(2*np.pi)-np.pi)
 def close(j):
  return np.minimum(dist(q[:,1:3],old[:,j:j+2]),dist(q[:,5:7],old[:,j:j+2]))
 # PYTHIA eta can have tiny floating point discrepancies for very forward partons.
 for j in (1,5):assert np.quantile(close(j)[known&good],.999)<1e-4
 merge=good&(dist(q[:,1:3],d['genaxis'])<.8)&(dist(q[:,5:7],d['genaxis'])<.8)
 return d,merge,good
def run():
 cases=['archive','zw210','zw210w','zw180','zw180w','fresh','hard']
 rows=[];annotations={};shards=[];trials=[]
 for w in cases[1:]:
  for i in range(4):
   name=w+f'_{i:02d}';g=BASE/'regen'/name/'generator.log'
   label=next(q.strip() for q in g.read_text(errors='replace').splitlines() if q.startswith('AUDIT '))
   shards.append(dict(shard=name,pythia_cut_zlo_zhi=label[6:],truth=sha(g.parent/'truth.txt'),qq=sha(BASE/'axes'/(name+'.txt')) if w!='hard' else 'no W'))
  annotations[w]=angles(w)
 for case in cases+[w+'_common' for w in cases[1:]]:
  w=case.split('_')[0]
  for s in ([1.,.975,1.025] if case=='archive' else [1.]):
   for tab in [7,10]:
    folder=HIST if case=='archive' and s==1 else ALT if s!=1 or 'common' in case else OUT
    f=folder/f'S{tab}_{case}_{s}.csv'
    with f.open() as fp:a=list(csv.DictReader(fp))
    assert sorted(int(b['trial']) for b in a)==list(range(20))
    q=a[0]
    margin=np.array([float(z['margin']) for z in a]);width=np.array([float(z['width']) for z in a])
    rec=dict(case=case,table=tab,sd_scale=s,file=f.name,count=sum(int(z['excluded']) for z in a),n_pool=int(q['n_pool']),replacements=int(q['n_replace']),reference=float(q['ref']),truth=float(q['truth']),delta=float(q['delta']),mean_width=width.mean(),mean_margin=margin.mean(),min_margin=margin.min(),max_margin=margin.max())
    assert rec['count']==int(sum(margin>0))
    if case!='archive':
     d,m,ok=annotations[w];h=np.ones(len(m),dtype=bool)
     if 'common' in case:h=(d['meta'][:,1]>=210)&(abs(d['meta'][:,5]-91)<=25)
     idx=np.flatnonzero(h);assert len(idx)==rec['n_pool']
     if tab==7:
      rng=np.random.default_rng(20261216);rng.permutation(16000)
      ii=idx[rng.permutation(len(idx))[:2400]]
     else:
      rng=np.random.default_rng(777);rng.choice(16000,10200,False);ii=idx[rng.choice(len(idx),1800,False)]
     rec.update(merged=int(m[ii].sum()),fraction=m[ii].mean(),unresolved=int((~ok[ii]).sum()),valid_only=m[ii][ok[ii]].mean(),mean_pt_jet=float(d['X'][ii,1].mean()),uid_hash=uid_hash(d['uid'][ii]))
    for z in a:
     tr=int(z['trial'])
     g=np.random.default_rng(55000+211*tr if tab==7 else 88000+137*tr+sum(map(ord,'W_2D_smooth'))%991)
     assert uid_hash(g.permutation(47999)[:16000])==z['mc']
     if tab==7:
      g.permutation(16000);g.permutation(15999)
      perm=g.permutation(16000)[:12000]
      rs=np.random.default_rng(20261216);rs.permutation(16000);rs.permutation(int(q['n_pool']))
      ordered=rs.permutation(16000)[perm]
      sub=ordered[ordered>=13600]-13600
     else:
      ordered=g.permutation(12000)
      sub=ordered[ordered>=10200]-10200
     assert len(sub)==int(z['sample_replaced'])
     z.update(n_merged=rec.get('merged'),merged_fraction=rec.get('fraction'),missing_qq=rec.get('unresolved'),sample_merged=int(m[ii[sub]].sum()) if case!='archive' else None,within_mix_order=uid_hash(ordered))
     trials.append(z)
    rows.append(rec)
    print(tab,case,s,rec['count'],round(rec.get('fraction',-1),4),rec.get('unresolved'),*[round(rec[k],6) for k in ['delta','mean_width','mean_margin']])
 write(OUT/'W_controls.csv',rows);write(OUT/'W_generation.csv',shards);write(OUT/'W_trials_final.csv',trials)
if __name__=='__main__':run()
