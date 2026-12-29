"""Untrusted optimizer for a common lower matrix on each y interval."""
import numpy as np
import scipy.optimize as opt
from .envelope import profile
from .angles import trig


def grid(e,c,x=20,z=40):
    h=e.h
    X=trig(h.M,x)
    Z=trig(h.N,z)
    X[1:]/=np.sqrt(2)
    Z[1:]/=np.sqrt(2)
    g=c[1:].transpose(3,0,1,2).reshape(-1,h.nx,h.nz)
    G=(X.T@g@Z).reshape(-1,3,3,x,z).transpose(0,3,4,1,2).reshape(-1,3,3)
    G[:,1,0]+=165
    return .5*(G+G.transpose(0,2,1))


def matrix(p):
    a,b,c,s=p
    return np.array([[a,-s,0],[-s,b,0],[0,0,c]])


def loss(p):
    u=np.linalg.eigvalsh(matrix(p))
    return np.sum(np.maximum(u,0)**1.5)+.03*u.sum()


def optimize(D):
    P=[]
    V=[]
    x=np.array([100.,100.,100.,60.])
    # Use a subset of constraints at a time. Actual check is independent.
    for i in range(30):
        w,v=np.linalg.eigh(D+matrix(x))
        a=w[:,0]
        if i and a.min()>-1.e-4:
            break
        keep=np.argsort(a)[:10]
        v=v[keep,:,0]
        P.extend(np.c_[v*v,-2*v[:,0]*v[:,1]])
        V.extend(-np.einsum('ki,kij,kj->k',v,D[keep],v))
        K=opt.LinearConstraint(P,V,np.inf)
        res=opt.minimize(loss,x,constraints=K,method='SLSQP',bounds=[(0,200)]*4,
                         options={'ftol':1.e-8,'maxiter':200})
        x=res.x
    return x


def run(path):
    d=profile()[0]
    z=np.load(path)
    a=[]
    for j,(sl,e) in enumerate(d.elements[:12]):
        c=z[str(j)]
        D=grid(e,c[:, :, :, ::2])
        x=optimize(D[::3])
        a.append(x)
        r=np.r_[np.ceil(x[:3]),np.round(x[-1])]
        err=-np.min(np.linalg.eigvalsh(grid(e,c,48,96)+matrix(r)))
        print(e.l,x.round(1),r,'error',round(err,4))
    return a
