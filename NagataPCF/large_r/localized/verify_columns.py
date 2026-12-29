"""Replay the uniform adjoint test after computing the proposals."""
import argparse
from pathlib import Path
import numpy as np
from src.rig.energy import check
from src.rig.planes import Planes
from src.rig.roll import inflate
from .adjoint import Panel,Totals
from .adjoint_tables import reduced
from .test_columns import all_observations,mesh,digest,table,rhs,name,WIDTH


def prepare(anti=False):
    d=mesh(anti)
    o=all_observations(anti)
    rows=table(o)
    data,S,err=reduced()
    panels=[Panel(e,*info,S) for ((sl,e),info) in zip(d.elements,data)]
    check(len(panels)==len(d.elements) and d.free and d.H==22,'test mesh')
    check(len(rows)==(997 if anti else 957),'observations')
    print('number',len(rows),'truncation',err,flush=True)
    return d,rows,digest(o),panels,err


def batch(native,path,setup,i):
    d,rows,label,panels,err=setup
    r=rows[i*WIDTH:(i+1)*WIDTH]
    with np.load(name(path,i),allow_pickle=False) as f:
        z=f['z']
        check(z.shape==(d.size,len(r)) and z.dtype==np.float64
              and str(f['label'])==label and np.max(abs(z))<=1.e5,
              'adjoint proposal')
    f=rhs(d,r)
    check(not np.any(f[-1]),'unassigned final mean load')
    balance=Totals(panels,len(r))
    for (sl,e),p in zip(d.elements,panels):
        v,amount,loss=p.apply(native,z[sl],f[sl])
        balance.add(p,v,amount,loss)
        del v
    return balance.finish(d.H)


def verify(path,workers=4,anti=False):
    setup=prepare(anti)
    n=len(setup[1])
    check(0<=setup[-1]<3.6e-6,'reduced base')
    native=Planes(workers,quarters=False)
    z=[]
    try:
        for i in range((n+WIDTH-1)//WIDTH):
            t=batch(native,Path(path),setup,i)
            print(i,*('%.8g'%a for a in t),flush=True)
            z.append(t)
    finally:
        native.close()
    # Column batches use the Frobenius norm, including the arithmetic errors.
    C,v,r,f=inflate(np.sqrt(np.sum(np.array(z)**2,axis=0)+1.e-280),10000)
    e=inflate(v+r+f+C*setup[-1],1000)
    print('gradient',C,'joint',v,'interior',r,'arithmetic',f)
    print('full defect',e)
    check(C<(2300 if anti else 1200) and e<.12,'adjoint bounds')
    return float(C),float(e)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('path')
    arg.add_argument('--workers',type=int,default=4)
    arg.add_argument('--anti',action='store_true')
    verify(**vars(arg.parse_args()))
