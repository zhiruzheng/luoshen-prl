from pathlib import Path
import sys,os,json,hashlib,csv
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=Path(os.environ.get('LUOS_AUDIT','../inputs'))
SRC=BASE/'original';FIX=ROOT/'corrected';OUT=ROOT/'regenerated';HIST=ROOT/'historical';EV=ROOT/'event_replay';ALT=ROOT/'sensitivity'
SHA='fb101e7dde8e9c13232e8f8deb654628190c24b2'
sys.path[:0]=[str(SRC/'src'),str(SRC/'experiments'),str(SRC/'simulation/run2_cms')]
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for a in iter(lambda:f.read(2**20),b''):h.update(a)
 return h.hexdigest()
def data(name):return json.loads((SRC/'results'/('real_cpp_'+name+'.json')).read_bytes())
def write(f,rows):
 rows=list(rows);f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',newline='',encoding='utf-8') as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def js(f,d):Path(f).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
def pool(name):return {k:v.astype(float) if k in ['X','Y','Y2','jes'] else v for k,v in np.load(BASE/'pool'/(name+'.npz'),allow_pickle=False).items()}
def mix(r,w):
 g=np.random.default_rng(20261216)
 ir=g.permutation(len(r['Y']))[:13600];iw=g.permutation(len(w['Y']))[:2400];p=g.permutation(16000)
 return {k:np.concatenate([r[k][ir],w[k][iw]])[p] for k in ['X','Y','uid']}
def rnames():return list(data('v3_final_audit')['paired_width_20tr'])
def uid_hash(a):return hashlib.sha256(np.asarray(a,'<i8').tobytes()).hexdigest()
