"""Read the direct quark daughters of any terminal W decay vertex in HepMC2."""
import sys,math
def finish(w,children):
 matches=[]
 for v in w:
  quarks=[q for q in children.get(v,[]) if 1<=abs(int(q[2]))<=5]
  if len(quarks)==2:matches.append(quarks)
 if len(matches)!=1:print('nan '*8);return
 a=[]
 for q in matches[0]:
  x,y,z=map(float,q[3:6]);pt=math.hypot(x,y)
  a.extend([pt,math.asinh(z/pt),math.atan2(y,x),float(q[7])])
 print(*a)
w=None
for line in sys.stdin.buffer:
 if line.startswith(b'E '):
  if w is not None:finish(w,children)
  w=set();children={};v=None
 elif line.startswith(b'V '):
  f=line.split();v=int(f[1]);orph=int(f[7])
 elif line.startswith(b'P '):
  f=line.split(None,3)
  if abs(int(f[2]))==24:w.add(int(line.split()[11]))
  if orph:orph-=1
  elif abs(int(f[2]))<=5:children.setdefault(v,[]).append(line.split())
if w is not None:finish(w,children)
