"""Real horizontal basis for numerical half-channel experiments.

An index i>0 is sqrt(2)cos(i X), i<0 is sqrt(2)sin(-i X); 0 is the
constant 1. The index I is the x phase of the leading component, and J
the z phase set by the shift-reflection. Coefficients are real on Y>=0.
"""
from functools import cached_property,lru_cache
from math import sqrt
import numpy as np
import scipy.sparse as sp
from scipy.fft import next_fast_len


def signed_index(k):
    """0, 1, -1, 2, -2, ..."""
    return ((k+1)//2)*(2*(k%2)-1)


def packed(k):
    return 2*abs(k)-(k>0)


@lru_cache(None)
def products(limit):
    """The at most two nonzero coefficients of phi_i phi_j within the cut."""
    indices=signed_index(np.arange(2*limit+1))
    table=np.zeros((2,len(indices),len(indices),2))
    for a,i in enumerate(indices):
        for b,j in enumerate(indices):
            x,y=abs(i),abs(j)
            if not i or not j:
                terms=[(i+j,1.)]
            elif i*j>0:
                terms=[(abs(x-y),1. if x==y else 1/sqrt(2)),(x+y,np.sign(i)/sqrt(2))]
            else:
                terms=[(-x-y,1/sqrt(2)),(-abs(x-y),-np.sign(i+j)/sqrt(2))]
            for t,(k,v) in enumerate(terms):
                if abs(k)<=limit:
                    table[t,a,b]=[packed(k),v]
    return table[:,:,:,0].astype(np.int32),table[:,:,:,1]


def trig(M,Q):
    y=(2*np.pi/Q)*np.arange(Q)
    t=np.outer(np.arange(1,M+1),y)
    A=np.ones((2*M+1,Q))
    A[1::2]=np.sqrt(2)*np.cos(t)
    A[2::2]=np.sqrt(2)*np.sin(t)
    return A


class Angles:
    def __init__(self,M,N,a=.5,b=1.5,anti=False,plain=False):
        self.M,self.N,self.a,self.b=M,N,a,b
        self.anti=bool(anti)
        self.plain=bool(plain)
        if plain and anti:
            raise ValueError('plain half-turn uses ordinary reflection')
        # Order toroidal, poloidal within each (real m,n) group.
        self.nx,self.nz=nx,nz=2*M+1,2*N+1
        self.c=C=nx*nz
        self.m=m=np.repeat(signed_index(np.arange(nx)),nz)
        self.n=n=np.tile((np.arange(nz)+1)//2,nx)
        self.pol=P=np.where(n>0,np.arange(C)%nz%2==0,(m!=0)&((m+self.anti)%2==0))
        self.par=(np.where(((m!=0)|self.anti)&(n==0)&~P,1,(-1.)**(n+1))
                  *np.where(m<0,-1,1)*(-1 if self.anti else 1))
        if self.plain:
            # Unshifted spanwise reflection and unshifted half-turn.
            # The first roll pair is odd in height. Every nonzero m
            # admits a spanwise-constant poloidal potential.
            P[n==0]=m[n==0]!=0
            self.par=np.where(m<0,1.,-1.)
        self.q=np.abs(b*n)
        self.p=np.abs(a*m)
        self.k2=self.p**2+self.q**2
        self.k=np.sqrt(self.k2)
        self.nd=C+np.count_nonzero(P)
        self.face=np.r_[np.arange(C),np.flatnonzero(P)]
        self.slope=np.arange(self.nd)>=C
        self.at_origin=np.where(self.slope,self.par[self.face]<0,self.par[self.face]>0)
        self.tags=tuple(zip(m.tolist(),n.tolist(),P.tolist()))
        self.rows=np.arange(C)
        self.resize={tag:i for i,tag in enumerate(self.tags)}
        self.texture=self.build()
        self.Qx=next_fast_len(3*M+1,real=True)
        self.Qz=next_fast_len(3*N+1,real=True)
        self.X,self.Z=trig(M,self.Qx),trig(N,self.Qz)

    def build(self):
        """Three lists of (shape, rows, x, z, coefficient)."""
        m,n,pol=self.m,self.n,self.pol
        j=n if self.plain else np.where((m+self.anti)%2==0,n,-n)
        mask=(n==0)&((m!=0)|self.anti)&~pol
        k=np.where(self.k>0,self.k,1.)
        p,q=self.p/k,self.q/k
        def part(h,S,x,z,v):
            return h,self.rows[S],x[S],z[S],v[S]
        return [
            [part(0,~pol&~mask,m,j,np.where(self.k==0,1.,q)),
             part(2,pol&(m!=0),-m,j,-np.sign(m)*p)],
            [part(1,pol,m,j,k)],
            [part(0,~pol&((m!=0)|mask),np.where(mask,m,-m),-j,
                  np.where(mask,1.,p*np.sign(m)*np.sign(j))),
             part(2,pol&(n>0),m,-j,-np.sign(j)*q)]]

    def grad(self,term,k):
        h,t,x,z,f=term
        if k==0:
            return h,t,-x,z,-(self.a*x)*f
        if k==2:
            return h,t,x,-z,-(self.b*z)*f
        return term

    def coord(self,x,z):
        return packed(x)*self.nz+packed(z)

    def velocity(self,fields):
        """fields[h] has axes (real angular coefficient, wall node)."""
        u=np.zeros((3,self.c,fields[0].shape[-1]))
        for s,parts in enumerate(self.texture):
            for h,i,x,z,f in parts:
                u[s,self.coord(x,z)]+=f[:,None]*fields[h][i]
        return u

    @cached_property
    def convection(self):
        """Map angular velocity components into local Jacobian entries.

        Key (s,t,r) uses test shape s, trial shape t and r=1 for a test
        wall derivative. The constant mode of the velocity can include S Y.
        """
        c=self.c
        terms={}
        px,cx=products(self.M)
        pz,cz=products(self.N)
        def pair(t,w,k,l):
            h,i,x,z,f=self.grad(t,l)
            b,j,r,s,g=w
            if not i.size or not j.size:
                return
            key=h,b,int(l==1)
            I=terms.setdefault(key,[[],[],[]])
            xv,zv=packed(x)[:,None],packed(z)[:,None]
            rv,sv=packed(r),packed(s)
            rows=i[:,None]*c+j
            for m in range(2):
                F=-cx[m,xv,rv]*f[:,None]*g
                a=k*c+self.nz*px[m,xv,rv]
                for n in range(2):
                    W=F*cz[n,zv,sv]
                    col=a+pz[n,zv,sv]
                    keep=W!=0
                    I[0].append(rows[keep].astype(np.int32))
                    I[1].append(col[keep].astype(np.int32))
                    I[2].append(W[keep])
        for i,eq in enumerate(self.texture):
            for t in eq:
                for j,q in enumerate(self.texture):
                    for w in q:
                        pair(t,w,i,j)
                    for w in eq:
                        pair(t,w,j,j)
        out={}
        for key,(I,J,V) in terms.items():
            A=sp.coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),
                            shape=(c*c,3*c)).tocsr()
            A.eliminate_zeros()
            out[key]=A
        return out

    @cached_property
    def rotation(self):
        R={}
        for p in (0,1):
            for s,i,x,z,f in self.texture[p]:
                for t,j,r,w,g in self.texture[1-p]:
                    A=R.setdefault((s,t),np.zeros((self.c,self.c)))
                    A[np.ix_(i,j)]+=(2*p-1)*f[:,None]*g*((x[:,None]==r)&(z[:,None]==w))
        return R

    def wall_data(self,raw,H):
        """Convert the code's positive complex coefficients to real potentials."""
        m,n,P=self.m,self.n,self.pol
        i=np.where(n==0,0,2*n-P)
        c=raw[abs(m),i].copy()
        k=np.where(self.k>0,self.k,1.)
        r=np.maximum(abs(m)*self.a,n*self.b)
        C=k/np.where(r>0,r,1.)*np.where(P,1.,1./H)
        phase=np.where(P|(m==0),1.,np.where(n>0,1j,-1j))
        mu=np.sqrt((1.+(m!=0))*(1.+(n!=0)))
        num=(m<0).astype(int)+((m%2==1)&(n>0))
        return (c*(C*phase*mu*1j**num)[:,None]).real
