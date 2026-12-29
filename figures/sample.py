"""Numerical illustration of the input polynomial at a sample wall height."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from large_r.localized.rational import profile, conversion, verify_traces, basis, raw_texture, unit, integers, UNIT
from large_r.localized.elements import pieces
d,c,S=profile()
C=verify_traces(d,c)
u=c/conversion(d)
H=64
data=[]
err=0
for sl,e in d.elements:
    y=np.linspace(e.l,e.r,17,endpoint=False)
    shapes,_=pieces((y-e.mid)/e.rad,e.rad,e.L)
    v=e.h.velocity([e.local(u[sl])@basis_row.T for basis_row in shapes])
    mean=-v[0,0]-C*y/H
    rms=np.sqrt(np.sum(v[:,1:]**2,axis=(0,1)))
    # Cross-check the plot against the exact rational shape table and the
    # real (unnormalized) angular convention at every plotted sample.
    h=e.h
    B,den=basis(e.rad,e.L)
    a=integers(e.local(c[sl]))
    P=np.polynomial.legendre.legvander((y-e.mid)/e.rad,e.L+3).T
    t=np.asarray(B[:3],float)/den@P
    comp=np.einsum("ij,kjl->kil",np.asarray(a,float)/UNIT,t)
    w=np.zeros_like(v)
    for i,parts in enumerate(raw_texture(h)):
        for j,idx,m,n,f in parts:
            sc=np.asarray(f,float)/(unit(h)**2*np.sqrt((1+(m!=0))*(1+(n!=0))))
            w[i,h.coord(m,n)]+=comp[j,idx]*sc[:,None]
    err=max(err,float(np.max(np.abs(w-v))))
    data.extend(zip(y,mean,rms))
data.extend([(26,C*(1-26/H),0.),(64,0.,0.)])

assert err<1e-11 and data[0][1]==0 and max(q[1] for q in data)<81
print('max angular mismatch', err,'C',C,'peak sampled lag',max(q[1] for q in data))
for i,name in enumerate(('lag','rms'),1):
    for limit in [8,64]:
        (HERE/'data'/f'{name}{limit}.dat').write_text(''.join(f'{row[0]:.7f} {row[i]:.7f}\n' for row in data if row[0]<=limit))
