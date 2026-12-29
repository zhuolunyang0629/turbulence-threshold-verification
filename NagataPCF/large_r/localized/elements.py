"""Numerical Legendre elements on 0<=Y<=H. No interval estimates.

Each Fourier potential has a value at each joint. A poloidal potential
also has a slope. Its clamped interior polynomials are double integrals of
Legendre polynomials; for toroidal potentials use single integrals.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander
from large_r.linear import primitives


def pieces(x,r,L):
    """Interpolation + moment basis. r is half the element length."""
    n=len(x)
    t=(x+1)/2
    h=2*r
    a=np.zeros((4,n,L+4))
    # d, psi, psi', psi''. The derivative of d is supplied separately.
    a[0,:,0]=1.-t
    a[0,:,2]=t
    a[1,:,:4]=np.stack([1-3*t*t+2*t**3,h*t*(t-1)**2,3*t*t-2*t**3,h*t*t*(t-1)],1)
    a[2,:,:4]=np.stack([6*t*(t-1)/h,3*t*t-4*t+1,6*t*(1-t)/h,3*t*t-2*t],1)
    a[3,:,:4]=np.stack([(12*t-6)/h**2,(6*t-4)/h,(6-12*t)/h**2,(6*t-2)/h],1)
    dd=np.zeros_like(a[0])
    dd[:,0]=-1./h
    dd[:,2]=1./h
    v,w=primitives(x,L)
    a[0,:,4:]=v[0]*np.sqrt(r)
    a[1,:,4:]=v[1]*(r*np.sqrt(r))
    a[2,:,4:]=v[2]*np.sqrt(r)
    a[3,:,4:]=w[2]/np.sqrt(r)
    dd[:,4:]=w[0]/np.sqrt(r)
    return (a[0],a[1],a[2]),(dd,a[2],a[3])


class Rule:
    def __init__(self,r,L,order=None):
        self.r,self.L=r,L
        x,w=leggauss(order or ((3*L+12)//2))
        self.x,self.w=x,r*w
        self.B,self.D=pieces(x,r,L)
        self.b=np.stack(self.B)
        self.d=np.stack(self.D)
        self.A=[M.T@(self.w[:,None]*M) for M in [self.D[0],self.B[0],self.D[2],
                                                self.B[2],self.B[1]]]
        self.project=[]
        for V in [self.D[0],self.D[2]]:
            a=V[:,4:].T*self.w
            self.project.append(a/(a@V[:,4:]).diagonal()[:,None])
        self.product={}
        for i in range(3):
            for j in range(3):
                for k in (0,1):
                    p=(self.D if k else self.B)[i]
                    t=self.w[:,None,None]*p[:,:,None]*self.B[j][:,None,:]
                    self.product[i,j,k]=t.reshape(len(x),-1)

    def stiffness(self,angles):
        a,b,c,d,e=self.A
        k=angles.k2[:,None,None]
        return np.where(angles.pol[:,None,None],c+2*k*d+k*k*e,a+k*b)

    def fields(self,c):
        return [c@f.T for f in self.B]


@lru_cache(None)
def rule(r,L,order=None):
    return Rule(r,L,order)


def raw_eval(c,y,H,pol):
    """Return values, first and highest derivatives of input potentials."""
    B,D=primitives(y/H,c.shape[1])
    m=pol[:,None]
    f=np.where(m,c@B[1].T,c@B[0].T)
    d=np.where(m,c@B[2].T,c@D[0].T)/H
    return f,d,np.where(m,(c@D[2].T)/(H*H),d)


class Element:
    """Ordering: two boundary groups separated by all the internal moments."""
    def __init__(self,horiz,left,right,L,start=None,end=None):
        self.h=h=horiz
        self.l,self.r,self.L=left,right,L
        self.rad=(right-left)/2
        self.mid=(left+right)/2
        self.g=rule(self.rad,L)
        self.y=self.g.x*self.rad+self.mid
        c=h.c
        start=np.ones(h.nd,bool) if start is None else start
        end=np.ones(h.nd,bool) if end is None else end
        n=c*(L+4)
        t=(L+4)*h.face+h.slope
        k=np.arange(n).reshape(c,L+4)[:,4:].ravel()
        self.which=np.r_[t[start],k,t[end]+2]
        self.na,self.nb=int(start.sum()),int(end.sum())
        self.size=self.which.size
        self.dims=(c,L+4)
        self.free=self.size-self.nb
        self.center=slice(self.na,self.free)
        self.ids=np.arange(n).reshape(c,L+4)
        self.stiff=self.g.stiffness(h)

    def local(self,x):
        v=np.zeros(self.dims)
        v.ravel()[self.which]=x
        return v

    def restrict(self,v):
        return v.ravel()[self.which]

    def fit(self,fn):
        t=self.g
        y=np.r_[self.l,self.r,self.y]
        f,d,D=fn(y)
        q=np.zeros(self.dims)
        q[:,[0,2]]=f[:,:2]
        q[self.h.pol,1]=d[self.h.pol,0]
        q[self.h.pol,3]=d[self.h.pol,1]
        q[:,4:]=np.where(self.h.pol[:,None],D[:,2:]@t.project[1].T,D[:,2:]@t.project[0].T)
        return self.restrict(q)

    def evaluate(self,x,y):
        B,D=pieces((y-self.mid)/self.rad,self.rad,self.L)
        v=self.local(x)
        m=self.h.pol[:,None]
        d=np.where(m,v@B[2].T,v@D[0].T)
        return np.where(m,v@B[1].T,v@B[0].T),d,np.where(m,v@D[2].T,d)

    def velocity(self,x):
        return self.h.velocity(self.g.fields(self.local(x)))

    def convection(self,U):
        """Matrix symmetrized in the two trial slots, prior to adding Stokes."""
        c,n=self.dims
        A=np.zeros((c*c,n*n))
        u=U.reshape(3*c,-1)
        for key,X in self.h.convection.items():
            A+=X@(u@self.g.product[key])
        return A.reshape(c,c,n,n)

    def matrix(self,x,S,omega=0.,residual=False,external=None):
        h=self.h
        r=self.g
        V=self.velocity(x) if external is None else external.copy()
        V[0,0]+=S*self.y
        n=h.c
        B=self.convection(V)
        if residual:
            z=self.local(x)
            f=np.einsum('ijpq,jq->ip',B,z,optimize=False)
            V[0,0]-=S*self.y
            # Equivalent to applying only half the nonlinear Jacobian.
            f-=.5*np.einsum('ijpq,jq->ip',self.convection(V),z,optimize=False)
            f+=np.einsum('ipq,iq->ip',self.stiff,z)
        if omega:
            for (a,b),A in h.rotation.items():
                t=r.B[a].T@(r.w[:,None]*r.B[b])
                B+=omega*A[:,:,None,None]*t
                if residual:
                    f+=omega*(A@z@t.T)
        B[h.rows,h.rows]+=self.stiff
        B=B.transpose(0,2,1,3).reshape(n*(self.L+4),-1)
        A=B[np.ix_(self.which,self.which)]
        return (A,self.restrict(f)) if residual else A

    def stiffness(self,x):
        return self.restrict(np.einsum('ipq,iq->ip',self.stiff,self.local(x)))

    def residual(self,x,S,omega=0.):
        """Independent weak residual on a tensor product quadrature grid."""
        h=self.h
        c=h.c
        r=self.g
        z=self.local(x)
        U=self.velocity(x)
        mean=U[0,0].copy()
        U[0,0]=0.
        # Convert the sparse real spectra to nodal values.
        Y=len(r.x)
        u=U.transpose(0,2,1).reshape(3,Y,h.nx,h.nz)
        t=(h.X.T@u)@h.Z
        base=(mean+S*self.y)[:,None,None]
        out=np.einsum('ipq,iq->ip',self.stiff,z)
        def back(f):
            return (((h.X@f)@h.Z.T)/(h.Qx*h.Qz)).reshape(Y,-1).T
        for i,parts in enumerate(h.texture):
            for j in range(3):
                if j<i:
                    continue
                y=t[i]*t[j]
                if i==0:
                    y+=(2. if j==0 else 1.)*base*t[j]
                v=back(y)
                for a,b in ([(i,j)] if i==j else [(i,j),(j,i)]):
                    for T in h.texture[a]:
                        s,idx,m,n,w=h.grad(T,b)
                        A=r.D[s] if b==1 else r.B[s]
                        out[idx]-=w[:,None]*(v[h.coord(m,n)]@(r.w[:,None]*A))
            if omega and i<2:
                U0=U[1-i].copy()
                if i:
                    U0[0]=mean
                for s,idx,m,n,w in parts:
                    out[idx]+=omega*(2*i-1)*w[:,None]*(U0[h.coord(m,n)]@(r.w[:,None]*r.B[s]))
        return self.restrict(out)
