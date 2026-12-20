"""Linux one-shot producer. All temporary ROOT files are streamed to a validated event table."""
import os,sys,time,tempfile,hashlib,subprocess,json,shutil,concurrent.futures,resource
from pathlib import Path
import numpy as np
TOP=Path(__file__).resolve().parents[2]
BASE=Path(os.environ['BASE'])
C=TOP/'compute/bin'
PL=TOP/'evidence/plans'
DATA=Path(os.environ.get('LS_FRESH_LINUX','secondary/fresh'))
DATA.mkdir(exist_ok=True,parents=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as fp:
  for b in iter(lambda:fp.read(524288),b''):h.update(b)
 return h.hexdigest()
def run(line):
 lab,mode,nn,seed,ds,cut,win,d2,kind=line.split()
 n=int(nn);dst=DATA/kind;dst.mkdir(parents=True,exist_ok=True)
 done=dst/(lab+'.json');path=dst/(lab+'.npz')
 if done.is_file():
  prior=json.loads(done.read_bytes())
  if prior['command']!=line or not path.exists() or sha(path)!=prior['features']:raise ValueError(lab+' bad restart')
  return
 if shutil.disk_usage(DATA).free<75*1024**2:raise RuntimeError('volume reserve')
 if path.is_file():raise ValueError('incomplete artifact, verify before reuse')
 with tempfile.TemporaryDirectory(prefix='ls112_',dir='/dev/shm') as td:
  td=Path(td)
  def file(s):return td/s
  def wait(p,s):
   if p.wait()!=0:raise RuntimeError(s+' '+file(s+'.log').read_text(errors='replace')[-500:])
  try:
   card=PL/'PF_scales.tcl' if kind=='pf' else BASE/'original/simulation/run2_cms/card_cms_prod.tcl'
   branches=['GenJet','Jet']+(['UniformUp','UniformDown','NeutralUp','NeutralDown'] if kind=='pf' else [])
   t=time.perf_counter();seedlist=[ds]+([d2] if d2!='0' else [])
   names=['r'+str(i) for i in range(len(seedlist))]
   sinks=names+(['angles'] if mode=='zw' else [])+['hash']
   for s in sinks+['feed']:os.mkfifo(file(s+'.fifo'))
   procs=[]
   # Processes are part of this single simulation job and share one nominal HepMC stream.
   for nm,det in zip(names,seedlist):
    file(nm+'.tcl').write_text('set RandomSeed '+det+'\n\n'+card.read_text())
    r=subprocess.Popen(['bash','-c','exec "$1" "$2" "$3" - < "$4"','_',BASE/'reader',file(nm+'.tcl'),file(nm+'.root'),file(nm+'.fifo')],
              stdout=file(nm+'.log').open('wb'),stderr=subprocess.STDOUT)
    procs.append((r,nm))
   if mode=='zw':
    p=subprocess.Popen(['bash','-c','exec /usr/bin/python3 "$1" < "$2"','_',TOP/'manuscript/audit/hepmc_axes.py',file('angles.fifo')],stdout=file('qq.txt').open('wb'),stderr=file('angles.log').open('wb'))
    procs.append((p,'angles'))
   p=subprocess.Popen(['sha256sum',file('hash.fifo')],stdout=file('hash.txt').open('wb'),stderr=file('hash.log').open('wb'))
   procs.append((p,'hash'))
   env=dict(os.environ,LD_PRELOAD=str(BASE/'lib/libpythia8.so'))
   p=subprocess.Popen([BASE/'generator',mode,nn,seed,file('feed.fifo'),cut,win,file('truth.txt')],env=env,stdout=file('generator.log').open('wb'),stderr=subprocess.STDOUT)
   procs.append((p,'generator'))
   con=subprocess.Popen(['bash','-c','f=$1;shift;exec tee "$@" <"$f" > /dev/null','_',file('feed.fifo'),*[file(s+'.fifo') for s in sinks]],stderr=file('tee.log').open('wb'))
   procs.append((con,'tee'))
   for proc,tag in procs:wait(proc,tag)
   genlog=file('generator.log').read_text(errors='replace')
   audit=next(a for a in genlog.splitlines() if a.startswith('AUDIT ')).split()
   assert float(audit[1])==8.31
   if cut!='default':assert float(audit[2])==float(cut)
   if win=='window':assert tuple(map(float,audit[3:]))==(66.,116.)
   truth=np.loadtxt(file('truth.txt'));assert len(truth)==n and (truth[:,0]==np.arange(n)).all()
   arrs=[];hashes=[]
   for nm in names:
    f=file(nm+'.root');hashes.append(sha(f))
    with file('skim.log').open('wb') as log:subprocess.run([C/'skim',f,file(nm+'.skim'),*branches],stdout=log,stderr=subprocess.STDOUT,check=True)
    a=np.fromfile(file(nm+'.skim'),np.float32).reshape(n,len(branches),9)
    if not np.isfinite(a).all():raise ValueError('invalid observable')
    arrs.append(a)
   z=arrs[0]
   if len(arrs)>1:
    assert np.array_equal(z[:,0],arrs[1][:,0])
   if kind=='pf' and (BASE/'regen'/lab/'truth.txt').exists():
    assert sha(BASE/'regen'/lab/'truth.txt')==sha(file('truth.txt'))
   store=dict(X=z[:,0,1:7],Y=z[:,1,1:7],has=z[:,:,0].astype(bool),ptHat=truth[:,1].astype('f4'))
   if mode=='zw' or kind=='pf' or '_ref_' in lab:
    store.update(genaxis=z[:,0,7:],z_kin=truth[:,2:6].astype('f4'))
   if mode=='zw':
    q=np.loadtxt(file('qq.txt')).astype('f4')
    assert q.shape==(n,8)
    store.update(qq=q,w_kin=truth[:,6:10].astype('f4'))
   if len(arrs)>1:
    store.update(Y2=arrs[1][:,1,1:7],has2=arrs[1][:,1,0].astype(bool))
   if kind=='pf':store.update(var=z[:,2:,1:7],axes=z[:,1:,7:])
   tmp=dst/(lab+'.tmp.npz');np.savez_compressed(tmp,**store)
   with np.load(tmp) as z:
    for k,a in store.items():assert np.array_equal(z[k],a,equal_nan=True)
   tmp.rename(path)
   r=dict(name=lab,command=line,version=audit[1],actual_cut=audit[2:],n=n,branches=branches,
          particles=sha(file('truth.txt')),hepmc_sha256=file('hash.txt').read_text().split()[0],
          card_hashes=[sha(file(tag+'.tcl')) for tag in names],root_hashes=hashes,features=sha(path),
          gen=int(seed),detector=list(map(int,seedlist)),calls=n*len(seedlist),wall=time.perf_counter()-t,
          kept=int(np.sum(store['has'][:,:2].all(axis=1)&store.get('has2',True))),
          n_invalid_qq=int(np.sum(~np.isfinite(store['qq']).all(1))) if mode=='zw' else 0)
   tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(r,sort_keys=True)+'\n');tmp.rename(done)
   print(lab,r['kept'],r['n_invalid_qq'],round(r['wall'],2),flush=True)
  except Exception as err:
   for p,_ in locals().get('procs',[]):
    if p.poll() is None:p.terminate()
   for f in td.glob('*.log'):
    print(lab,f.name,f.read_text(errors='replace')[-420:],flush=True)
   raise
if __name__=='__main__':
 lines=(PL/(sys.argv[1]+'.jobs')).read_text().strip().splitlines()
 if len(sys.argv)>3:lines=lines[int(sys.argv[3]):int(sys.argv[4])]
 assert len(set(q.split()[0] for q in lines))==len(lines)
 with concurrent.futures.ThreadPoolExecutor(int(sys.argv[2])) as e:list(e.map(run,lines))
