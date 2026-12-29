"""Propose piecewise constant coefficient bounds. No verified estimates here."""
import numpy as np
from pilot import *
from large_r.localized.angles import trig
from large_r.localized.fit_envelope import optimize,matrix
from math import ceil
import warnings

A=403/512
B=3/2
EPS=3/22
S0=210.
GAMMA=1/16

def grid(h,C,x,z):
    return (trig(h.M,x).T @ C.swapaxes(-1,-2).reshape(-1,h.nx,h.nz) @ trig(h.N,z)).reshape(*C.shape[:-2],-1,x,z)
def size(C):
    return float(np.max(np.sqrt(np.sum(C**2,axis=tuple(range(C.ndim-3))))))
def coef(e,x,eps,flow_speed):
    V,G=kinematics(e,x,eps)
    h=e.h
    r=e.y
    U=V[0,0].copy()+S0*r*(1-eps*r*.5)+flow_speed
    D=G[0,1,0].copy()+S0*(1-eps*r)
    V[0,0]=0
    G[0,1,0]=0
    # In the exterior of the compact wave interval only mean strain enters.
    GG=G.copy()
    if e.l>=4 or e.r<=-4:
        GG[:,:,h.nz:]=0
    GG[0,1,0]=D
    W=grid(h,GG,16,32).reshape(3,3,-1).transpose(2,0,1)
    H=.5*(W+W.transpose(0,2,1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p=optimize(H[::7])
    l=np.r_[np.ceil(p[:3]),np.round(p[-1])]
    q=grid(h,GG,32,64).reshape(3,3,-1).transpose(2,0,1)
    C=.5*(q+q.transpose(0,2,1))
    err=ceil(max(0.,-np.min(np.linalg.eigvalsh(C+matrix(l))))+2)
    l[:3]+=err
    F=grid(h,V,32,64)
    R=grid(h,G,32,64)
    # Layout x,y,z,s,A,B,D,G,Umin,Umax,max U'
    values=[size(F[0]),size(F[1:]),size(R[0,0]),size(R)]
    return np.r_[l,np.ceil(4*np.array(values)+1)/4,np.min(U)-3,np.max(U)+3,
                  np.max(abs(D))+3]


def proposal(path='axis5',verbose=False):
    p,x,S=data(path)
    out={}
    for sl,e in p.elements:
        if e.l<-10 or e.r>6:continue
        row=coef(e,x[sl],p.eps,p.speed)
        out[(e.l,e.r)]=row
        if verbose:
            print('%g'%e.l,*['%.4g'%f for f in row],flush=True)
    return out


if __name__=="__main__":
    P=proposal(*sys.argv[1:],verbose=True)
    np.savetxt('/private/tmp/c11bounds.txt',np.array([np.r_[l,r,row] for (l,r),row in P.items()]))

