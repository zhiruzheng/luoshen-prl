from common import *
import time,concurrent.futures
os.environ['LUOSHEN_G4_RUN_ROOT']=str(BASE)
import run_inpac_v10_selective_pu as m
td=BASE/'S19';td.mkdir(exist_ok=True)
def work(t):
 d,mu,i,j=t
 f=td/f'{d}_{mu}_{i}_{j}.json'
 if not f.exists():
  a=time.time()
  ch=m._run_block3_chunk(t)
  tmp=f.with_suffix('.'+str(os.getpid())+'.tmp')
  tmp.write_text(json.dumps(ch,default=lambda x:x.tolist(),allow_nan=False))
  try:os.link(tmp,f)
  except FileExistsError:
   if sha(tmp)!=sha(f):raise RuntimeError("conflicting chunk results")
  tmp.unlink()
  print(t,round(time.time()-a,1),flush=True)
 return str(f)
if __name__=='__main__':
 jobs=[(d,mu,i,i+10) for i in range(0,100,10) for mu in [200,140,40] for d in ['pf','calo']]
 if 'tail' in sys.argv:
  # Independent high-numbered chunks, using the identical unmodified computation.
  with concurrent.futures.ProcessPoolExecutor(max_workers=int(sys.argv[1]),initializer=m._load_globals) as e:
   list(e.map(work,jobs[43:][::-1]))
  sys.exit(0)
 with concurrent.futures.ProcessPoolExecutor(max_workers=int(sys.argv[1]),initializer=m._load_globals) as e:
  names=list(e.map(work,jobs))
 b=m._merge_block3_chunks([json.loads(Path(f).read_bytes()) for f in names])
 js(EV/'S19.json',b)
