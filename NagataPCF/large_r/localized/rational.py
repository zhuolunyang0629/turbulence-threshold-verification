"""Exact rational Fourier and element conventions for the localized profile.

The file stores ordinary real trig amplitudes divided by k (with k=1
in this divisor at the origin). Interior shapes here omit the sqrt(r)
common to all three potentials in the numerical solver. The entries are
dyadics with at most BITS fractional places. No normalization via a
floating square root is part of the exact velocity.
"""
from math import isqrt,lcm
from functools import lru_cache
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from src.rig.energy import check
from .mesh import readmesh,Mesh

BITS=88
UNIT=1<<BITS
CORE=Path(__file__).with_name('core.npz')


def wall_frequency(a):
    """The original frequency and ten rational interpolation nodes."""
    q=Q(float(a))
    j=(q-Q(64447824335,2**39))*2**16
    return j.denominator==1 and abs(j)<=5 and Q(117,1000)<q<Q(118,1000)


def unit(h):
    """Common dyadic denominator D for both frequencies."""
    D=max(float(h.a).as_integer_ratio()[1],float(h.b).as_integer_ratio()[1])
    check((((2<=D<=2**40 and .5<=h.a<=1) or
            (D==2**44 and h.a==8675908533647/2**44)) and h.b==1.5) or
          (D==2**39 and h.b==.75 and wall_frequency(h.a)),
          'local frequencies')
    return D


def weights(h):
    """D^2 k^2 and multiplicity of positive Fourier coefficients."""
    D=unit(h)
    m,n=h.m.astype(object),h.n.astype(object)
    return ((int(D*h.a)*m)**2+(int(D*h.b)*n)**2,
            (1+(h.m!=0))*(1+(h.n!=0)))


def factor(h):
    """Numerical coordinates -> rational coordinates, before radial rescaling."""
    k,v=weights(h)
    D=unit(h)
    return np.sqrt(float(D**2)*v/np.asarray(np.where(k,k,D**2),float))


def conversion(d):
    i,j,s=d.coordinates()
    r=.5*np.diff(d.points)
    return factor(d.angles)[i]*np.sqrt(np.where(s<2,1.,r[np.minimum(j,len(r)-1)]))


def propose(source,path=CORE,drop=0.):
    d,x,S,omega=readmesh(source)
    c=np.where(abs(x)<drop,0.,x)*conversion(d)
    raw=np.ldexp(np.rint(np.ldexp(c,BITS)),-BITS)
    np.savez_compressed(path,raw=raw,points=d.points,cuts=d.cuts)


def profile(path=CORE,a=.75,S=165):
    with np.load(path,allow_pickle=False) as f:
        pts,cuts,raw=f['points'],f['cuts'],f['raw']
    check(pts.dtype==np.float64 and pts.ndim==1 and 5<=len(pts)<=64
          and pts[0]==0. and pts[-1]<=32. and np.array_equal(4*pts,np.rint(4*pts))
          and np.all((np.diff(pts)>=.25)&(np.diff(pts)<=2.)),'mesh points')
    check(cuts.shape==(len(pts)-1,3) and cuts.dtype.kind=='i'
          and np.all(cuts>=1) and np.all(cuts<=[32,40,20])
          and np.all(np.diff(cuts[:,:2],axis=0)<=0),'spectral cuts')
    d=Mesh(pts,*cuts.T,a=a)
    check(raw.dtype==np.float64 and raw.shape==(d.size,) and np.isfinite(raw).all()
          and np.max(abs(raw))<=256. and
          np.array_equal(np.rint(np.ldexp(raw,BITS)),np.ldexp(raw,BITS)),'rational data')
    return d,raw,S


def integers(c):
    return np.frompyfunc(int,1,1)(np.ldexp(c,BITS))


def raw_texture(h):
    """Matching slots (d,psi,psi'), with integer multipliers divided by D^2."""
    m,n,P=h.m,h.n,h.pol
    j=n if getattr(h,'plain',False) else np.where((m+h.anti)%2==0,n,-n)
    special=(n==0)&((m!=0)|h.anti)&~P
    k,_=weights(h)
    D=unit(h)
    p,q=int(D*h.a)*abs(m).astype(object),int(D*h.b)*n.astype(object)
    def part(a,t,x,z,v):
        return a,np.flatnonzero(t),x[t],z[t],v[t]
    return [
        [part(0,~P&~special,m,j,np.where(k==0,D**2,D*q)),
         part(2,P&(m!=0),-m,j,-D*np.sign(m)*p)],
        [part(1,P,m,j,k)],
        [part(0,~P&((m!=0)|special),np.where(special,m,-m),-j,
              np.where(special,np.where(k==0,D**2,D*p),D*p*np.sign(m)*np.sign(j))),
         part(2,P&(n!=0),m,-j,-D*np.sign(j)*q)]]


def differentiate(t,j,h):
    """Angular part of the derivative. Denominator is now D^3."""
    a,i,m,n,f=t
    D=unit(h)
    if j==0:
        return a,i,-m,n,-int(D*h.a)*m*f
    if j==2:
        return a,i,m,-n,-int(D*h.b)*n*f
    return a,i,m,n,D*f


def antiderivative(p):
    # All inputs to this routine vanish in coefficient zero.
    g=np.full_like(p,0)
    assert p[0]==0
    for j in range(1,len(p)-1):
        if p[j]:
            v=p[j]*Q(1,2*j+1)
            g[j+1]+=v
            g[j-1]-=v
    return g


@lru_cache(None)
def basis(rad,L):
    """Six shape matrices over a common denominator, columns Legendre modes."""
    r=Q(float(rad))
    n=L+4
    arr=np.zeros((6,n,n),dtype=object)
    d,v,h,e,h2,f=arr
    # Linear and cubic Hermite interpolation on [-1,1].
    d[0,:2]=[Q(1,2),Q(-1,2)]
    d[2,:2]=[Q(1,2),Q(1,2)]
    e[0,0]=-1/(2*r)
    e[2,0]=1/(2*r)
    # Second derivatives span the first two Legendre polynomials.
    f[0,1]=3/(2*r*r)
    f[1,:2]=[-1/(2*r),3/(2*r)]
    f[2,1]=-3/(2*r*r)
    f[3,:2]=[1/(2*r),3/(2*r)]
    def first(p,v0):
        a=p.copy()
        a[0]=0
        y=r*antiderivative(a)
        y[0]+=v0+r*p[0]
        y[1]+=r*p[0]
        return y
    for i in range(4):
        h[i]=first(f[i],int(i==1))
        v[i]=first(h[i],int(i==0))
    for i in range(L):
        j=i+4
        e[j,i+1]=Q(1+isqrt(2*i+2),1)/r
        d[j]=r*antiderivative(e[j])
        f[j,i+2]=Q(1+isqrt(2*i+4),1)/r
        h[j]=r*antiderivative(f[j])
        v[j]=r*antiderivative(h[j])
    h2[:]=h
    scale=lcm(*(a.denominator for a in arr.flat))
    out=np.frompyfunc(lambda x:int(x*scale),1,1)(arr)
    return out,scale


def multiply(c,T):
    """Sparse integer row transforms, suitable for either shape direction."""
    z=np.zeros((len(c),T.shape[1]),dtype=object)
    for j,k in zip(*np.nonzero(T)):
        z[:,k]+=c[:,j]*T[j,k]
    return z


def verify_traces(d,raw):
    """Match actual local coefficient arrays, independent of the index builder."""
    h=d.angles
    old=None
    for (sl,e),idx in zip(d.elements,d.faces):
        a=e.local(raw[sl])
        check((a[~e.h.pol][:,[1,3]]==0).all(),'spurious slopes')
        left,right=np.zeros((2,h.c,2))
        left[idx]=a[:,:2]
        right[idx]=a[:,2:4]
        if old is not None:
            check(np.array_equal(left,old),'joint trace')
        else:
            check((left[h.par<0,0]==0).all() and (left[h.par>0,1]==0).all(),
                  'central parity')
        old=right
    check((old[1:]==0).all(),'wall support')
    return -float(old[0,0])
