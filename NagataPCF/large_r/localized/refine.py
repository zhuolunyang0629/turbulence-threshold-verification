"""Compute a finite equilibrium proposal. Residual norms here omit modes."""
import time
import sys
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator,gmres
from .channel import read
from .mesh import nested,readmesh
from .precondition import TwoLevel
from .action import Linear


def shifts(e,p,K):
    return p*(30*np.exp(-.6*e.l**2))


def refine(d,x,S,tol=1.5e-12,limit=12,coarse=(3,5)):
    t=time.monotonic()
    s=d.diagonal
    P=None
    for j in range(limit):
        f=d.residual(x,S)
        err=la.norm(f/s)
        print('rescaled residual',j,'%.3g'%err,'raw %.3g'%la.norm(f),
              'elapsed %.1f'%(time.monotonic()-t),flush=True)
        if err<tol:
            return x
        J=Linear(d,x,S)
        if P is None:
            P=TwoLevel(d,x,S,(*coarse,d.L),shifts)
        op=LinearOperator((d.size,d.size),matvec=lambda v:s*P.solve(J.apply(v/s)),dtype=float)
        a=P.solve(f)*s
        v=[]
        # Inexact Newton. This tolerance is only used to find a candidate.
        r=min(.01,max(1.e-8,tol/10/err))
        u,flag=gmres(op,a,rtol=r,restart=24,maxiter=6,callback=v.append,callback_type='pr_norm')
        if flag:
            raise ArithmeticError(f'GMRES failed at {v[-1]}')
        print('linear steps',len(v),'correction %.4g'%la.norm(u),flush=True)
        x=x-u/s
    raise ArithmeticError('iteration limit')


def compute(start,path,M,N,L,H=24,tol=1.5e-12):
    d0,x0,S,_=(readmesh if 'cuts' in np.load(start) else read)(start)
    d=nested(M,N,L,H,d0.a,d0.b)
    x=d.transfer(d0,x0)
    print('size',d.size,flush=True)
    x=refine(d,x,S,tol)
    d.save(path,x,S)
    print('stats',d.diagnostics(x,S),flush=True)
    h=d.angles
    e=np.bincount(d.coordinates()[0],x*d.gradient(x))
    print('log10 harmonic energies (square root)')
    print('m',np.log10(np.sqrt(np.bincount(abs(h.m),e))).round(2))
    print('n',np.log10(np.sqrt(np.bincount(h.n,e))).round(2))
    return d,x,S


if __name__=='__main__':
    compute(*sys.argv[1:3],*map(int,sys.argv[3:]))
