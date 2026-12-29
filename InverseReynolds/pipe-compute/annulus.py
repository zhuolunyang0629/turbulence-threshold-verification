"""Planar core and first-order curvature obstruction. Exploratory, binary64 only.

The starting profile and solenoidal Galerkin code are from NagataPCF/large_r.
All files there are read-only here. Run python3 -B annulus.py for a test.
"""
from pathlib import Path
import sys
import os

BASE=Path(__file__).resolve().parents[2]/'NagataPCF'
sys.dont_write_bytecode=True
sys.path.insert(0,str(BASE))
import numpy as np
import scipy.linalg as la
from large_r.localized.channel import Factor
from large_r.localized.mesh import Mesh
from large_r.localized.elements import Element
from large_r.localized.angles import signed_index,packed
from functools import lru_cache
from time import monotonic

@lru_cache(None)
def source():
    with np.load(BASE/'large_r/localized/core.npz') as f:
        d=Mesh(f['points'],*f['cuts'].T,a=.75,b=1.5)
        raw=f['raw']
    i,j,s=d.coordinates()
    h=d.angles
    mult=(1+(h.m!=0))*(1+(h.n!=0))
    k=np.where(h.k>0,h.k,1.)
    r=.5*np.diff(d.points)
    conv=(np.sqrt(mult)/k)[i]*np.sqrt(np.where(s<2,1.,r[np.minimum(j,len(r)-1)]))
    return d,raw/conv

class Complement(Mesh):
    """S-even, H-odd displacements, pinning the axial mean at zero.

    Add a rank-one term in the first element to break axial translation.
    """
    def __init__(self,d,border=1.,slot=(-1,0,False)):
        super().__init__(d.points,*d.cuts.T,d.a,d.b,d.free)
        sl,e=self.elements[0]
        h=e.h
        start=~h.at_origin.copy()
        start[0]=False
        end=np.isin((h.face*(e.L+4)+h.slope+2),e.which)
        ne=Element(h,e.l,e.r,e.L,start,end)
        n2=ne.size-e.size
        self.elements=[(slice(0,ne.size),ne)]+[
            (slice(sl.start+n2,sl.stop+n2),f) for sl,f in self.elements[1:]]
        self.size+=n2
        self.phase=idx=np.flatnonzero(ne.which==(h.resize[slot]*(e.L+4))).item()
        self.border=border
        if border:
            matrix=ne.matrix
            def fixed(*args,**kwargs):
                A=matrix(*args,**kwargs)
                A[idx,idx]+=border
                return A
            ne.matrix=fixed

def conversion(d,x,q,transform):
    """Map between scalar directions with related mesh coordinates."""
    out=np.empty(q.size)
    for (sl,e),(tt,f) in zip(d.elements,q.elements):
        out[tt]=f.restrict(transform(e,e.local(x[sl])))
    return out

def axialdiff(e,x):
    h=e.h
    # cos derivative is -sin, sin derivative is cos.
    k=np.arange(h.c).reshape(h.nx,h.nz)
    return (h.m*h.a)[:,None]*x[k[packed(-signed_index(np.arange(h.nx)))].ravel()]

def hderiv(T,h,j):
    """Derivative on trigonometric coefficient axis -2, 0=x,2=z."""
    k=np.arange(h.c).reshape(h.nx,h.nz)
    m=signed_index(np.arange(h.nx))
    n=signed_index(np.arange(h.nz))
    if j==0:
        return T[...,k[packed(-m)].ravel(),:]*(h.a*np.repeat(m,h.nz))[:,None]
    return T[...,k[:,packed(-n)].ravel(),:]*(h.b*np.tile(n,h.nx))[:,None]

def products(T,h):
    """Symmetric products of a three-component Fourier field, mean removed."""
    Y=T.shape[-1]
    u=T.transpose(0,2,1).reshape(3,Y,h.nx,h.nz)
    v=(h.X.T@u)@h.Z
    a,b=np.triu_indices(3)
    F=(h.X@(v[a]*v[b]))@h.Z.T
    F=F.reshape(6,Y,-1).transpose(0,2,1)/(h.Qx*h.Qz)
    out=np.empty((3,3,h.c,Y),dtype=T.dtype)
    out[a,b]=F
    out[b,a]=F
    return out

def kinematics(e,x,eps):
    """Velocity and cylindrical gradient in the axial, inward, azimuthal frame."""
    J=1.-eps*e.y
    c=e.local(x)
    g=e.g
    h=e.h
    V=h.velocity([c@A.T for A in g.B])
    D=h.velocity([c@A.T for A in g.D])
    V=V.astype(J.dtype,copy=False)
    D=D.astype(J.dtype,copy=False)
    # Piola map leaves the separately represented axial mean unchanged.
    V[:2,1:]/=J
    D[:2,1:]=(D[:2,1:]+eps*V[:2,1:])/J
    G=np.stack((hderiv(V,h,0),D,hderiv(V,h,2)),axis=1)
    G[1,2]+=eps*V[2]
    G[2,2]-=eps*V[1]
    G[:,2]/=J
    return V,G

def pair(e,T,eps,add=None):
    """Weighted weak pairing of T with Piola test gradient in cylindrical geometry."""
    J=1.-eps*e.y
    h=e.h
    g=e.g
    out=np.zeros(e.dims,dtype=T.dtype)
    for i,parts in enumerate(h.texture):
        for term in parts:
            s,idx,m,n,w=term
            M=h.coord(m,n)
            # component multiplier v_i -> v_i/J for i=0,1 excluding pure mean
            mult=np.where(((i<2)&(M[:,None]!=0)),1./J,1.)
            corr=np.where(((i<2)&(M[:,None]!=0)),eps/J,0.)
            B=(corr*J)*T[i,1,M]
            if i==1:B-=eps*T[2,2,M]
            if i==2:B+=eps*T[1,2,M]
            if add is not None:
                B+=J*add[i,M]
            z=(B*(mult*g.w))@g.B[s]
            z+=(T[i,1,M]*(J*mult*g.w))@g.D[s]
            out[idx]+=w[:,None]*z
            for j in (0,2):
                _,p,v,r,a=h.grad(term,j)
                out[p]+=a[:,None]*((T[i,j,h.coord(v,r)]*(mult*(J if j==0 else 1.)*g.w))@g.B[s])
    return e.restrict(out)

def residual(d,x,S,eps,q=None,speed=0.):
    """Weak residual in a specified testing space q on the same half-cell."""
    q=d if q is None else q
    out=np.zeros(q.size,dtype=np.result_type(float,eps,speed))
    for (sl,e),(tt,f) in zip(d.elements,q.elements):
        V,G=kinematics(e,x[sl],eps)
        U=V[0,0].copy()+S*e.y*(1.-eps*.5*e.y)+speed
        V[0,0]=0
        T=G.astype(out.dtype,copy=False)-products(V,e.h)
        T[0]-=U*V
        T[:,0]-=U*V
        out[tt]+=pair(f,T,eps)
    return out

def numbers(d,x,S=165,check=False):
    q=Complement(d)
    data=[e.velocity(x[sl]) for sl,e in d.elements]
    J=Factor(q,None,S,external=data)
    b=np.zeros(q.size)
    b[q.phase]=q.border
    psi=J.adjoint(b)
    obs=residual(d,x,S,1.e-20j,q).imag*1.e20
    speed=residual(d,x,S,0.,q,1.e-20j).imag*1.e20
    strength=la.norm(psi*q.diagonal)
    result=np.array([psi@obs,psi@speed,strength,la.norm(obs/q.diagonal),x[-1]])
    if check:
        dx=conversion(d,x,q,axialdiff)
        m=np.zeros(q.size)
        for (sl,e),v in zip(q.elements,data):
            m[sl]+=e.matrix(None,S,external=v)@dx[sl]
        print('null check',la.norm((m-dx[q.phase]*b)/q.diagonal),'phase',dx[q.phase],
              'psi_j',psi[q.phase], 'psi norm',strength,'speed',psi@speed)
        print('internal residual',la.norm(d.residual(x,S)/d.diagonal),
              'external residual',la.norm(residual(d,x,S,0.)/d.diagonal))
    return result

def model(M,N,L,H=8,points=None,a=.75,b=1.5):
    if points is None:
        pts=np.array([0,.25,.5,.75,1,1.25,1.5,2,2.5,3,3.5,4,5,6,7,8,10,12,14,16,18,20,22,24,26],float)
        pts=pts[pts<=H]
    else:
        pts=np.asarray(points)
    cuts=np.array([(M,N,L) if y<1.5 else (min(M,5),min(N,6),L) if y<3 else
                   (min(M,3),min(N,4),L) if y<6 else (min(M,2),min(N,3),L)
                   for y in pts[:-1]])
    return Mesh(pts,*cuts.T,a,b)

def start(d):
    # Project from the high-resolution supplied core, using only active modes.
    p,x=source()
    if np.array_equal(d.points,p.points[:len(d.points)]) and np.all(d.cuts<=p.cuts[:len(d.cuts)]):
        out=np.empty(d.size)
        for (sl,e),(tt,f) in zip(p.elements,d.elements):
            k=np.array([e.h.resize[t] for t in f.h.tags])
            out[tt]=f.restrict(e.local(x[sl])[k,:f.L+4])
        return out
    return d.transfer(p,x)

if __name__=='__main__':
    t=monotonic()
    spec=list(map(int,sys.argv[1:])) or [3,4,5]
    d=model(*spec)
    print('size',d.size,flush=True)
    x=start(d)
    print('begin',d.diagnostics(x,165),flush=True)
    x=d.newton(x,165,refresh=2,verbose=True)
    print('done',d.diagnostics(x,165),flush=True)
    print('obstruction, speed, norm, rhs, mean',numbers(d,x,check=True),flush=True)
    print('seconds',monotonic()-t,flush=True)
