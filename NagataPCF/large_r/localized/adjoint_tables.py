"""Enclosed tables for the compact tests. See adjoint.md."""
from functools import lru_cache
import numpy as np
from src.rig.roll import Ball,U,norm,transpose,inflate,dot
from src.rig.energy import check
from src.rig.adjoint_grid import cosine,gauss,root
from .angles import Angles
from .rational import basis,profile,CORE,weights,raw_texture,unit
from .residual import Velocity
from .elements import Element
from .mesh import common


def round_table(x,n=12):
    return Ball(x,inflate(n*U*abs(x)))


def matrix_error(x):
    k=x.x.shape[-1]
    return float(inflate(norm(Ball(x.r))+4*k*U*norm(x),1000))


@lru_cache(None)
def shapes(r,L):
    W,b=basis(r,L)
    s=np.r_[np.ones(4),np.full(L,np.sqrt(r))]
    return round_table(np.asarray(W,float)/float(b)*s[None,:,None])


@lru_cache(None)
def wall(r,L,K):
    # Use the first K Legendre coefficients before Gauss integration.
    # The adjoint force has degree strictly less than K.
    B=shapes(r,L)
    P,w=gauss(int(K))
    m=min(L+4,K)
    return B[:,:,:m]@(P[:m]*root(2*r*w))


@lru_cache(None)
def gram(r,L,J):
    """Five stiffness factors from test degree L into dual order J>=L."""
    check(J>=L,'stiffness band')
    d=shapes(r,J)
    c=shapes(r,L)
    n=L+4
    w=round_table(2*r/(2*np.arange(n)+1))
    return (d[:,:,:n]*w)@transpose(c)


def stiffness(h,r,L,J):
    A=gram(r,L,J)
    t=h.k2[:,None,None]
    k=Ball(t,inflate(8*U*t))
    p=h.pol[:,None,None]
    P=A[5]+(k*2)*A[2]+k*k*A[1]
    T=A[3]+k*A[0]
    G=np.where(p,P.x,T.x)
    R=np.where(p,P.r,T.r)
    # Frobenius bound by tag for the coefficient and action errors.
    e=R+4*(L+4)*U*abs(G)
    err=inflate(np.sqrt((e*e).sum((1,2))+1.e-280),5000)
    return G,err


def stiff_error(q,e):
    # q[angular,input,columns].
    check(q.size<10**8,'stiffness input size')
    a=(q*q).sum((1,2))
    return float(inflate(np.sqrt(np.sum(a*e*e)+1.e-280),q.size))


def energy(d,raw):
    """Squared weighted norm, by the first derivative tables at Gauss points."""
    total=0.
    for sl,e in d.elements:
        h=e.h
        k,nu=weights(h)
        # Recover the common trig and polarization factors of the raw data.
        D=unit(h)**2
        scale=np.sqrt(np.asarray(np.where(k,k,D),float)/(float(D)*nu))
        c=e.local(raw[sl])*scale[:,None]
        c[:,4:]/=np.sqrt(e.rad)
        K=e.L+4
        B=wall(e.rad,e.L,K)
        v=round_table(c)@B
        w=np.where((h.m!=0)&(e.r>4),e.r,0.)
        p=h.pol
        r=np.where(p,2*h.k2+w,h.k2+w)
        a=v.upper()
        z=np.where(p[:,None],a[5]**2,a[3]**2)
        z+=r[:,None]*np.where(p[:,None],a[2]**2,a[0]**2)
        z+=(h.k2*(h.k2+w)*p)[:,None]*a[1]**2
        check(z.size<=10**7,'tail size')
        total=inflate(total+np.sum(z),10**7)
    return float(inflate(total,1000))


def reduced(path=CORE,M=15,N=20,L=13,reader=profile,loss_factor=20.):
    d,raw,S=reader(path)
    i,j,t=d.coordinates()
    h=d.angles
    z=(abs(h.m[i])>M)|(h.n[i]>N)|(t>=L+2)
    v=np.where(z,0.,raw)
    # Compact product bound in the unweighted gradient norm, both sectors.
    loss=float(inflate(loss_factor*np.sqrt(energy(d,raw-v)),1000))
    data=[]
    for sl,e in d.elements:
        m,n,l=min(M,e.h.M),min(N,e.h.N),min(L,e.L)
        b=Element(Angles(m,n,d.a,d.b,plain=e.h.plain),e.l,e.r,l)
        c=e.local(v[sl])[common(e.h,b.h),:l+4].copy()
        data.append((b,c))
    return data,S,loss


@lru_cache(None)
def angles(m,n,shift):
    """Unnormalized evaluation on a full X or half Z grid."""
    from .angles import signed_index
    i=signed_index(np.arange(2*m+1))
    if shift:
        a=cosine(2*n)
        j=abs(i)[:,None]*(2*np.arange(n)+1)-n*(i<0)[:,None]
        return a[j%(4*n)]
    a=cosine(n)
    j=2*abs(i)[:,None]*np.arange(n)-(n//2)*(i<0)[:,None]
    return a[j%(2*n)]


def at_grid(e,c,S,K,nx,nz):
    """Velocity centers and max entry error, without quadrature weights."""
    v=Velocity(e,c,S)
    h=e.h
    n=e.L+4
    a=np.zeros((3,h.c,n),dtype=object)
    den=unit(h)**2*v.den
    for i,terms in enumerate(raw_texture(h)):
        for b,k,m,l,f in terms:
            a[i,h.coord(m,l)]+=v.p[b][k]*f[:,None]
    check(den%256==0 and int(32*S)==32*S,'background dyadics')
    a[0,0,:2]+=np.array([int(8*e.mid),int(8*e.rad)],object)*(den//256*int(32*S))
    T=round_table(np.asarray(a,float)/float(den))
    C=T@gauss(int(K))[0][:n]
    X=transpose(angles(h.M,nx,False))
    Z=angles(h.N,nz,True)
    def reshape(z):
        return z.transpose(0,2,1).reshape(3,K,h.nx,h.nz)
    B=X@Ball(reshape(C.x),reshape(C.r))@Z
    return B.x.transpose(0,2,3,1).copy(),float(inflate(np.max(B.r),1000))
