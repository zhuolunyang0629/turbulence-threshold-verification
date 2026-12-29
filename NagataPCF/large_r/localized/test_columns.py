"""Write batches of numerical adjoints. No test files need to be trusted."""
from pathlib import Path
import argparse
from hashlib import sha256
import time
import numpy as np
from .duals import Solver,trial
from .observe import all_observations

WIDTH=16


def mesh(anti=False):
    return trial(18,17,11,22,anti=anti)


def table(o):
    return [(b,j) for b in o for j in range(len(b.P))]


def digest(o):
    q=sha256()
    for b in o:
        q.update(b.P.tobytes())
    return q.hexdigest()


def rhs(d,rows):
    y=np.zeros((d.size,len(rows)))
    for k,(b,j) in enumerate(rows):
        y[b.mapped(d),k]=b.P[j]
    return y


def name(path,i):
    return Path(path)/('z%03d.npz'%i)


def run(path,rank=0,step=1,anti=False):
    t=time.monotonic()
    d=mesh(anti)
    o=all_observations(anti)
    rows=table(o)
    label=digest(o)
    s=Solver(d)
    Path(path).mkdir(exist_ok=True)
    print('columns',len(rows),'hash',label,flush=True)
    for i in range(rank,(len(rows)+WIDTH-1)//WIDTH,step):
        batch=rows[i*WIDTH:(i+1)*WIDTH]
        F=rhs(d,batch)
        z=np.zeros_like(F)
        stats=[]
        for k,f in enumerate(F.T):
            u=s.solve(f,tol=8.e-8,rtol=2.e-9)
            z[:,k]=u
            stats.append((s.iterations,np.sqrt(d.gradient(u)@u)))
        np.savez(name(path,i),z=z,label=label)
        its,sizes=zip(*stats)
        print(i,len(its),max(its),round(float(np.linalg.norm(sizes)),5),
              'elapsed %.1f'%(time.monotonic()-t),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('rank',type=int,nargs='?',default=0)
    p.add_argument('step',type=int,nargs='?',default=1)
    p.add_argument('--anti',action='store_true')
    run(**vars(p.parse_args()))
