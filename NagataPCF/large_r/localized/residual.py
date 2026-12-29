"""Full weak residual at zero rotation in the variable-width channel.

Fourier-Legendre fluxes use the integer quadrature and FFT in src.rig.fixed.
The stiffness, projection and matching of endpoint forces are rational.
"""
from math import lcm
import time
import numpy as np
from src.rig import fixed
from src.rig.energy import check
from src.rig.roll import Ball,norm,inflate
from .angles import Angles
from .mesh import common
from .rational import (UNIT,CORE,basis,weights,raw_texture,differentiate,
                       factor,integers,multiply,profile,verify_traces,unit)


class Velocity:
    odd=False

    def __init__(self,e,c,S):
        h=e.h
        self.e=e
        self.S=S
        self.shape=int(h.M),int(h.N),int(e.L)
        B,b=basis(e.rad,e.L)
        self.p=[multiply(integers(c),t) for t in B]
        self.den=b*UNIT

    def words(self):
        """Ordinary complex Fourier coefficients divided into real and imaginary."""
        h=self.e.h
        M,N,L=self.shape
        _,nu=weights(h)
        a=np.zeros((3,M+1,N+1,2,L+4),dtype=object)
        den=self.den*4*unit(h)**2
        for i,parts in enumerate(raw_texture(h)):
            for s,idx,m,n,f in parts:
                phase=(m<0).astype(int)+(n<0)
                v=f*(4//nu[idx])*np.where(phase==0,1,-1)
                ids=(i,abs(m),abs(n),phase%2)
                # Each addend can contain both phases of the same mode.
                np.add.at(a,ids,self.p[s][idx]*v[:,None])
        for j,t in enumerate([self.e.mid,self.e.rad]):
            check(int(32*self.S)==32*self.S and den%256==0,'dyadic shear')
            a[0,0,0,0,j]+=int(t*8)*int(32*self.S)*(den//256)
        # Four copies suffice for every component of the ordinary array.
        bound=(4*int(np.sum(abs(a)))+den-1)//den
        q=(a<<fixed.BITS)//den
        check(bound<2**19 and np.max(abs(q))<2**126,'fixed Fourier words')
        return fixed.pack(q),bound


def stiffness(v):
    """Testing scalings are unnormalized. Integrals use the local average."""
    e=v.e
    h=e.h
    k,nu=weights(h)
    D=unit(h)**2
    g=np.where(k,k,D)*(4//nu)
    # g/(4D) = kbar^2 / multiplicity. The next denominator is D^2.
    L=2*e.L+7
    a=np.zeros((h.c,L+4),dtype=object)
    B,b=basis(e.rad,L)
    mass=2*np.arange(e.L+4)+1
    r=lcm(*map(int,mass))
    w=np.array([r//int(m) for m in mass],dtype=object)
    for i,f in [(0,k*D),(1,k*k),(2,2*D*k),(3,D*D),(5,D*D)]:
        keep=h.pol==(i not in (0,3))
        a[keep]+=multiply(v.p[i][keep],(B[i,:,:e.L+4]*w).T)*(g*f)[keep,None]
    return a,4*D**3*r*b*v.den


def project(h,L,rad,moments):
    """Pair all flux moments against gradients of the full set of tests."""
    K=L+4
    B,b=basis(rad,L)
    w=np.zeros((h.c,K),dtype=object)
    count=moments.shape[-1]
    row=((0,1,2),(1,3,4),(2,4,5))
    check(count==L,'test length')
    for i,parts in enumerate(raw_texture(h)):
        for term in parts:
            for j in range(3):
                s,idx,m,n,f=differentiate(term,j,h)
                keep=f!=0
                idx,m,n,f=[v[keep] for v in (idx,m,n,f)]
                z=s+3*(j==1)
                phase=(m<0).astype(int)+(n<0)
                T=B[z,:,:count].T
                for k in range(0,len(idx),1024):
                    t=slice(k,k+1024)
                    c=moments[row[i][j],abs(m[t]),abs(n[t]),phase[t]%2]
                    # Re(i^phase * flux) has signs +,-,-. Convection has
                    # one more minus sign in the weak stress.
                    a=f[t]*np.where(phase[t]==0,-1,1)
                    w[idx[t]]+=multiply(fixed.unpack(c),T)*a[:,None]
    return w,unit(h)**3*b*fixed.UNIT


def element(native,e,c,S):
    v=Velocity(e,c,S)
    F,r=fixed.moments(native,v)
    h=Angles(2*e.h.M,2*e.h.N,e.h.a,e.h.b)
    L=2*e.L+7
    b,p=project(h,L,e.rad,F)
    a,q=stiffness(v)
    den=lcm(p,q)
    b*=den//p
    b[common(h,e.h)]+=a*(den//q)
    # Multiply by actual interval length.
    b*=int(8*e.rad)
    return h,b,4*den,r


def upper(c,den):
    """Upper magnitudes after exact addition, before binary64 norm bounds."""
    z=np.asarray(abs(c),dtype=float)/float(den)
    check(den.bit_length()<=900 and np.isfinite(z).all(),'rational magnitude')
    return inflate(z,32)


class Balance:
    """Dual norm bound using orthogonal interior moments and trace inequalities."""
    def __init__(self,d,*,wall=False):
        self.wall=wall
        self.h=Angles(2*d.M,2*d.N,d.a,d.b,plain=getattr(d,'plain',False))
        self.previous=np.zeros((self.h.c,2),dtype=object)
        self.den=1
        self.trace=np.zeros(self.h.c)
        self.interior=0.
        self.error=0.

    def joint(self,Y,b,den):
        h=self.h
        qden=lcm(self.den,den)
        t=self.previous*(qden//self.den)+b*(qden//den)
        if not Y and self.wall:
            t[:]=0
        elif not Y:
            t[h.par<0,0]=0
            t[h.par>0,1]=0
        check(not np.any(t[~h.pol,1]),'slope in toroidal residual')
        q=upper(t,qden)*factor(h)[:,None]
        q[h.pol,0]/=h.k[h.pol]
        q[0,0]*=np.sqrt(Y)
        r=np.sqrt((q*q).sum(axis=1)/np.where(h.k>0,h.k,1.)+1.e-280)
        self.trace=inflate(self.trace+r,1000)
        return norm(Ball(r))

    def add(self,e,h,b,den,error):
        ids=common(self.h,h)
        a=np.zeros_like(self.previous)
        a[ids]=b[:,:2]
        v=self.joint(e.l,a,den)
        self.previous[:]=0
        self.previous[ids]=b[:,2:4]
        self.den=den
        # Taking the interior test in the numerical normalization gives
        # squared derivative/second derivative mass at least two.
        t=upper(b[:,4:],den)*factor(h)[:,None]*np.sqrt(e.rad/2.)
        r=norm(Ball(t))
        self.interior=inflate(self.interior+r*r,1000)
        self.error=inflate(self.error+8*np.sqrt(2*e.rad)*float(error),1000)
        return v,r

    def finish(self,H):
        last=self.joint(H,np.zeros_like(self.previous),1)
        return (float(inflate(norm(Ball(self.trace)),10000)),
                float(inflate(np.sqrt(self.interior),10000)),
                float(inflate(self.error,10000)),last)


def verify(path=CORE,workers=4,verbose=False,reader=profile,offset=(85.48,85.49),
           fundamentals=(-10,-34),tolerance=3.4e-11):
    d,raw,S=reader(path)
    C=verify_traces(d,raw)
    check(offset[0]<C<offset[1],'mean offset')
    sl,e=d.elements[0]
    center=e.local(raw[sl])[:,0]
    check(center[e.h.resize[1,0,False]] < fundamentals[0] and
          center[e.h.resize[0,1,False]] < fundamentals[1],'fundamental harmonics')
    t=time.monotonic()
    native=fixed.Fixed(workers)
    out=Balance(d)
    try:
        for sl,e in d.elements:
            h,b,den,error=element(native,e,e.local(raw[sl]),S)
            v,r=out.add(e,h,b,den,error)
            if verbose:
                print('%g joint %.4g interiors %.4g time %.2f'%
                      (e.l,v,r,time.monotonic()-t),flush=True)
    finally:
        native.close()
    v,r,e,last=out.finish(d.H)
    total=float(inflate(v+r+e,1000))
    print('H, offset',d.H,C)
    print('joints',v,'including outer trace',last)
    print('interiors',r,'flux arithmetic',e)
    print('total',total,flush=True)
    check(total<tolerance,'full dual residual')
    return total


if __name__=='__main__':
    verify(verbose=True)
