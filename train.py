import numpy as np,json,os
K=np.array([2,4,8,16])
x=np.arange(128)[:,None]/128
def train(seed,boost):
 r=np.random.default_rng(seed)
 a=np.array([1,1,1,boost])
 y=np.sin(2*np.pi*x*K+r.uniform(0,2*np.pi,4))@a[:,None]
 p=[]
 for i,j in zip([1,64,64,64,64],[64,64,64,64,1]):
  p.extend([r.normal(size=(i,j))*np.sqrt(2/i),r.uniform(-.2,.2,(1,j))])
 m=[0]*10;v=m.copy();frames=[]
 for t in range(6001):
  h=[x]
  for i in range(0,10,2):
   z=h[-1]@p[i]+p[i+1];h.append(np.maximum(z,0) if i<8 else z)
  d=z-y
  if t%50==0:
   b=2*abs(np.fft.rfft(z[:,0])[K])/128/a
   frames.append([t,round(float(np.mean(d*d)),7),b.round(5).tolist(),z[:,0].round(5).tolist()])
  d=d/64
  for i in range(8,-1,-2):
   if i<8:d*=h[i//2+1]>0
   g=h[i//2].T@d;db=d.sum(0,keepdims=True)
   if i:d=d@p[i].T
   for j,u in [(i,g),(i+1,db)]:
    m[j]=.9*m[j]+.1*u;v[j]=.999*v[j]+.001*u*u
    p[j]-=.001*(m[j]/(1-.9**(t+1)))/(np.sqrt(v[j]/(1-.999**(t+1)))+1e-8)
 print(seed,boost,[next((f[0] for f in frames if f[2][i]>=.8),None) for i in range(4)],frames[-1][:3],flush=True)
 return dict(seed=seed,boost=boost,y=y[:,0].round(5).tolist(),f=frames)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(3) as pool:
  data=list(pool.map(train,[11,22,33]*2,[1]*3+[2]*3))
 open(os.path.join(os.path.dirname(__file__),'runs.js'),'w').write('const runs='+json.dumps(data,separators=(',',':')))
