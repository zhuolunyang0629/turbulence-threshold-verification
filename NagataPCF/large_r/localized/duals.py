"""Untrusted searches for compact adjoint tests."""
import time
import numpy as np
from scipy.linalg import norm
from scipy.sparse.linalg import gmres,LinearOperator
from .mesh import Mesh
from .rational import profile,conversion
from .observe import POINTS,ORDERS,trace,observations
from .action import Linear
from .refine import TwoLevel,shifts


def trial(M=17,N=14,L=8,H=16,a=.75,b=1.5,anti=False):
    j=np.flatnonzero(POINTS==H).item()
    m=np.minimum(M,[M]*10+[14,11,8,6,4,3,3,3,3,3,3,3,3,3])
    n=np.minimum(N,[N]*10+[11,10,10,10,10,10,10,7,6,5,4,4,4,4])
    l=np.maximum(L,list(ORDERS)+[12]*8)
    return Mesh(POINTS[:j+1],m[:j],n[:j],l[:j],a,b,anti=anti)


class Solver:
    def __init__(self,d,coarse=(3,5),reader=profile):
        self.d=d
        self.s=d.diagonal
        v,u,S=reader()
        base=Mesh(d.points,*d.cuts.T,d.a,d.b,d.free) if d.anti else d
        self.x=x=base.transfer(v,u/conversion(v))
        self.J=Linear(base,x,S)
        self.J.d=d
        self.P=TwoLevel(d,x,S,(*coarse,d.L),shifts,base=base if d.anti else None)
        self.action=LinearOperator((d.size,d.size),matvec=self.apply,dtype=float)

    def apply(self,w):
        return self.s*self.P.solve(self.J.apply(w/self.s,True),True)

    def solve(self,b,tol=1.e-7,rtol=1.e-7):
        a=self.s*self.P.solve(b,True)
        runs=[]
        x,info=gmres(self.action,a,restart=25,maxiter=7,atol=tol,rtol=rtol,
                     callback=runs.append,callback_type='pr_norm')
        self.iterations=len(runs)
        self.info=info
        return x/self.s


def embed(d,v,w):
    """Extend the mean by its final value, imposing zero on the other modes."""
    x=np.zeros(d.size)
    from .observe import lookup
    tab=lookup(d)
    i,j,k=v.coordinates()
    idx=np.fromiter((tab[v.angles.tags[a],int(b),int(c)] for a,b,c in zip(i,j,k)),
                    int,count=v.size)
    x[idx]=w
    for i in range(len(v.points),len(d.points)):
        x[tab[(0,0,False),i,0]]=w[-1]
    return x,idx


class Extended:
    """Numerical comparison using some extra modes and the simple dual bound."""
    def __init__(self,v,extra=(4,4,5)):
        a=tuple(np.array(l)+k for l,k in zip(v.cuts.T,extra))
        d=self.d=Mesh(np.r_[v.points,v.H+1],*[np.r_[s,s[-1]] for s in a],v.a,v.b)
        z,r,S=profile()
        self.J=Linear(d,d.transfer(z,r/conversion(z)),S)
        self.tmp,self.i=embed(d,v,np.zeros(v.size))
        self.joint=d.coordinates()
        self.weights(d)

    def weights(self,d):
        i,j,t=self.joint
        h=d.angles
        k=h.k[i]
        a=1./np.sqrt(np.where(k,k,1.))
        a[k==0]=np.sqrt(d.points[j[k==0]])
        pos=(t==0)&h.pol[i]
        a[pos]/=k[pos]
        self.a=a
        self.free=t>=2

    def test(self,x,b,local=False):
        z=self.tmp
        z[self.i]=x
        z[-1]=x[-1]
        y=self.J.apply(z,True)
        y[self.i]-=b
        d=self.d
        h=d.angles
        f=self.free
        i,j,t=self.joint
        v=np.bincount(i[f],y[f]**2,minlength=h.c)*.5
        ell=np.bincount(i[~f],abs(y[~f]*self.a[~f]),minlength=h.c)
        if local:
            w=y.copy()
            w[f]*=2**-.5
            w[~f]*=self.a[~f]
            a,b,c=self.joint
            for g in [abs(h.m[a]),h.n[a],b,c]:
                print(np.sqrt(np.bincount(g,w*w)).round(6).tolist())
        return np.sqrt(v.sum()),norm(ell),norm(y/d.diagonal),np.argmax(ell),np.argmax(v)


def example(s,ex,b,j,local=False):
    t=time.monotonic()
    rhs=np.zeros(s.d.size)
    rhs[b.mapped(s.d)]=b.P[j]
    y=s.solve(rhs)
    a=np.sqrt(s.d.gradient(y)@y)
    short=norm((s.J.apply(y,True)-rhs)/s.s)
    r,l,u,i,k=ex.test(y,rhs,local)
    print(b.m,b.n,j,'time %.2f'%(time.monotonic()-t),'steps',s.iterations,
          'norm %.4g short %.2g int %.3g end %.3g diag %.3g'%(a,short,r,l,u),
          ex.d.angles.tags[i],ex.d.angles.tags[k],flush=True)
    return y
