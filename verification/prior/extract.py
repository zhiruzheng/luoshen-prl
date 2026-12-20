from common import *
import uproot, awkward as ak
from extract_k2_shard import _extract_6d_from_tree as original
def extract(f):
 with uproot.open(f) as r:
  t=r['Delphes']
  def one(k):
   def a(j):return t[k+'/'+k+'.'+j].array(library='ak')
   def vec(x):return ak.to_numpy(ak.fill_none(x,0.)).astype(float)
   def first(s):return vec(ak.firsts(a(s)))
   good=ak.to_numpy(ak.num(a('PT')))>0
   tau=ak.firsts(a('Tau[5]'));sd=ak.firsts(a('SoftDroppedP4[5]'))[:,0]
   ms=vec(sd.fE)**2-(vec(sd.fP.fX)**2+vec(sd.fP.fY)**2+vec(sd.fP.fZ)**2)
   v=np.column_stack([np.maximum(first('Mass'),0.),first('PT'),np.clip(vec(tau[:,1])/np.maximum(vec(tau[:,0]),1e-6),0,1.5),np.sqrt(np.maximum(ms,0.)),first('NCharged')+first('NNeutrals'),abs(first('Eta'))]).astype('f4')
   return good,v,np.stack([first('Eta'),first('Phi')],1).astype('f4')
  return one('GenJet'),one('Jet')
def combine(group,items):
 cache=BASE/'pool';cache.mkdir(exist_ok=True)
 stream=[];rows=[]
 for name,mode,n,gen,ds,cut,win,s2,s3 in items:
  path=BASE/'regen'/name
  assert (path/'done').exists(),name
  d1=path/'d1.root'
  (hg,x,axis),(hj,y,reax)=extract(d1)
  if name.endswith('_00'):
   a=original(d1)
   assert np.array_equal(hg,a[0]) and np.array_equal(hj,a[2])
   np.testing.assert_allclose(x,a[1],rtol=0,atol=2.e-5)
   np.testing.assert_allclose(y,a[3],rtol=0,atol=2.e-5)
  meta=np.loadtxt(path/'truth.txt')
  assert len(x)==len(meta)==int(n)
  h=hg&hj
  out=dict(X=x,Y=y,genaxis=axis,axis=reax,meta=meta,uid=int(gen)*10000+np.arange(len(x)))
  row=dict(shard=name,channel=mode,generator=gen,detector=ds,cut=cut,z=win,seed2=s2,crn=s3,raw=len(x),no_gen=int((~hg).sum()),no_reco=int((~hj).sum()),sha1root=sha(d1),sidecar=sha(path/'truth.txt'))
  if int(s2):
   (a,b,_),(ok,y2,_)=extract(path/'d2.root');h&=a&ok
   assert np.max(abs(x[h]-b[h]))<1e-4
   out['Y2']=y2;row['sha2root']=sha(path/'d2.root')
   out['jes']=np.zeros_like(y);out['crn']=np.full(len(y),bool(int(s3)))
   if int(s3):
    (a,b,_),(ok,ys,jsaxis)=extract(path/'jes.root');h&=a&ok
    assert np.max(abs(x[h]-b[h]))<1e-4
    out['jes']=ys;row['shajes']=sha(path/'jes.root')
    np.savez_compressed(cache/(name+'_crn.npz'),raw=y,jes=ys,axis=reax,jsaxis=jsaxis,keep=h,valid=hj,valid_jes=ok)
  row['kept']=int(h.sum());rows.append(row);stream.append({k:v[h] for k,v in out.items()})
 print(group,sum(q['kept'] for q in rows),flush=True)
 full={k:np.concatenate([i[k] for i in stream]) for k in stream[0]}
 assert np.unique(full['uid']).size==len(full['uid'])
 np.savez_compressed(cache/(group+'.npz'),**full)
 write(OUT/(group+'_shards.csv'),rows)
if __name__=='__main__':
 lines=[a.split() for a in (ROOT/'run2.jobs').read_text().splitlines()]
 for group in sys.argv[1:] or dict.fromkeys(a[0].split('_')[0] for a in lines):
  combine(group,[r for r in lines if r[0].startswith(group+'_')])
