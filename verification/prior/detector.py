from common import *
def migration():
 z=np.load(BASE/'server/prod_data/nom_monash_crn_jes25.npz')
 bins=np.array(data('k2_delphes_showdown')['meta']['bin_edges'])
 rows=[];methods=[('original_JES',z['Y1'].astype(float),z['Y1_jes'].astype(float))]
 items=[dict(np.load(p)) for p in sorted((BASE/'pool').glob('nom_*_crn.npz'))];assert len(items)==6
 a={k:np.concatenate([q[k] for q in items]) for k in items[0]}
 valid=a['valid']&a['valid_jes']
 methods.append(('regenerated_JES',a['raw'][valid].astype(float),a['jes'][valid].astype(float)))
 for s in [.975,1.025]:
  y=z['Y1'].astype(float);ys=y.copy();ys[:,3]*=s
  methods.append(('groomed_'+str(s),y,ys))
 out={'n_raw':len(valid),'neither':int(sum(~(a['valid']|a['valid_jes']))),'only_nom':int(sum(a['valid']&~a['valid_jes'])),'only_shift':int(sum(~a['valid']&a['valid_jes'])),'both':int(sum(valid)),'leading_axis_moved_gt_1e-5':int(sum(valid&(np.max(abs(a['axis']-a['jsaxis']),axis=1)>1e-5)))}
 for label,y,ys in methods:
  for j,name in enumerate(['m','pt','tau21','mSD','multiplicity','abs_eta']):
   b=y[:,j];w=ys[:,j];mask=b>({0:5,1:50,3:5}.get(j,0))
   row=dict(test=label,observable=name,n=len(b),ratio_n=int(mask.sum()),median_ratio=float(np.median(w[mask]/b[mask])),changed_gt_1e_5=int(sum(abs(w-b)>1e-5)),mean_shift=float((w-b).mean()))
   if j in [0,3]:
    row['bin_migrations']=int(sum(np.digitize(b,bins[1:-1])!=np.digitize(w,bins[1:-1])))
    row['window_enter']=int(sum(((b<68)|(b>=92))&(w>=68)&(w<92)))
    row['window_exit']=int(sum(((w<68)|(w>=92))&(b>=68)&(b<92)))
   if j==1:
    for th in [150,200,250]:
     row['pt_up_'+str(th)]=int(sum((b<th)&(w>=th)))
     row['pt_down_'+str(th)]=int(sum((b>=th)&(w<th)))
   rows.append(row)
 write(EV/'JES.csv',rows);js(OUT/'JES_selection.json',out);print(out)
 for r in rows[:6]:print(r['observable'],r['median_ratio'],r['changed_gt_1e_5'],r.get('bin_migrations',r.get('pt_up_250')))
def stress():
 import inspect
 os.environ['LUOSHEN_G4_RUN_ROOT']=str(BASE)
 import run_inpac_v10_selective_pu as m
 src=inspect.getsource(m._run_block3_chunk)
 # Only R1, mSD. Remove unrelated fits. No changed objective.
 src=src[:src.index('    pu_specs =')]+'''    pu_specs = [("pu_12k",12000),("pu_24k",24000)]
 '''.rstrip()+'\n'+src[src.index('    methods ='):]
 src=src.replace('                A0_qt, A1_qt, A0_qc, A1_qc = tgt_mats[tkey]', '                if reg!="r1":continue\n                A0_qt, A1_qt, A0_qc, A1_qc = tgt_mats[tkey]')
 src=src.replace('if t_start == 0:', 'if False:')
 m.OBS_CERT=['mean_mSD'];exec(src,m.__dict__)
 rows=[]
 for mu in [200,140]:
  m._load_globals()
  base=json.loads((BASE/f'S19/pf_{mu}_0_10.json').read_bytes())['rec']['mean_mSD']['r1']
  def add(p,values):
   for i in range(10):
    a,b,c=[values[u]['w'][i] for u in ('k1_24k','pu_12k','full_12k')]
    rows.append(dict(mu=mu,trial=i,event_calo_fraction=p,single=a,pu=b,full=c,gain_pu=a-b,gain_full=a-c))
  add(0,base)
  for p in [0.,.1*mu/200]:
   for j,cache in enumerate(m._G.values()):
    for vi,v in enumerate(['1','ind','fhs']):
     k=f'p{mu}_{v}'
     if k not in cache:continue
     mask=np.random.default_rng(9317+mu*100+10*j+vi).random(len(cache['X']))<p
     for suffix in ('','_has'):cache[k+suffix][mask]=cache['c'+k[1:]+suffix][mask]
   val=m._run_block3_chunk(('pf',mu,0,10))['rec']['mean_mSD']['r1']
   if p==0:
    for method in ('k1_24k','pu_12k','full_12k'):np.testing.assert_allclose(val[method]['w'],base[method]['w'],atol=1e-9,rtol=0.)
   else:add(p,val)
  write(ALT/'PF_Calo_stress.csv',rows)
if __name__=='__main__':
 if 'stress' in sys.argv:stress()
 else:migration()
