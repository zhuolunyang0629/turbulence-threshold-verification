"""Unverified stationary pressure-free equations on a half-channel mesh."""
from pathlib import Path
import numpy as np
import scipy.linalg as la
from large_r.wave import padded
from .angles import Angles
from .elements import Element,raw_eval


class Factor:
    def __init__(self,d,x,S,omega=0.,external=None):
        self.d=d
        self.data=[]
        Schur=0.
        for j,(sl,e) in enumerate(d.elements):
            if external is None:
                A=e.matrix(x[sl],S,omega)
            else:
                A=e.matrix(None,S,omega,external=external[j])
            A[:e.na,:e.na]+=Schur
            n=e.free
            lu=la.lu_factor(np.asfortranarray(A[:n,:n]),overwrite_a=True,check_finite=False)
            E=la.lu_solve(lu,A[:n,n:],check_finite=False)
            B=A[n:,:n].copy()
            Schur=A[n:,n:]-B@E
            self.data.append((lu,E,B))
        self.top=la.lu_factor(Schur,check_finite=False) if Schur.size else None

    def solve(self,b):
        y=b.copy()
        for (sl,e),(lu,E,B) in zip(self.d.elements,self.data):
            z=y[sl]
            n=e.free
            z[:n]=la.lu_solve(lu,z[:n],check_finite=False)
            if e.nb:
                z[n:]-=B@z[:n]
        if self.top is not None:
            k=self.d.elements[-1][1].nb
            y[-k:]=la.lu_solve(self.top,y[-k:],check_finite=False)
        for (sl,e),(lu,E,B) in zip(self.d.elements[::-1],self.data[::-1]):
            z=y[sl]
            if e.nb:
                z[:e.free]-=E@z[e.free:]
        return y

    def adjoint(self,b):
        y=b.copy()
        for (sl,e),(lu,E,B) in zip(self.d.elements,self.data):
            z=y[sl]
            if e.nb:
                z[e.free:]-=E.T@z[:e.free]
        if self.top is not None:
            k=self.d.elements[-1][1].nb
            y[-k:]=la.lu_solve(self.top,y[-k:],trans=1,check_finite=False)
        for (sl,e),(lu,E,B) in zip(self.d.elements[::-1],self.data[::-1]):
            z=y[sl]
            if e.nb:
                z[:e.free]-=B.T@z[e.free:]
            z[:e.free]=la.lu_solve(lu,z[:e.free],trans=1,check_finite=False)
        return y


class Channel:
    def __init__(self,M,N,L,points,a=.5,b=1.5,free=True):
        self.M,self.N,self.L=M,N,L
        self.a,self.b,self.free=a,b,free
        self.angles=h=Angles(M,N,a,b)
        self.points=np.array(points,dtype=float)
        assert self.points[0]==0. and (np.diff(self.points)>0).all()
        self.H=self.points[-1]
        self.elements=[]
        offsets=0
        end=np.zeros(h.nd,bool)
        end[0]=free
        for j,(r,t) in enumerate(zip(self.points,self.points[1:])):
            e=Element(h,r,t,L if np.isscalar(L) else int(L[j]),
                      h.at_origin if j==0 else None,
                      end if j+2==len(self.points) else None)
            self.elements.append((slice(offsets,offsets+e.size),e))
            offsets+=e.free
        self.size=offsets+int(free)

    def fit(self,fn):
        z=np.empty(self.size)
        for sl,e in self.elements:
            z[sl]=e.fit(fn)
        return z

    def from_raw(self,raw):
        h=self.angles
        u=padded(raw,(self.M+1,2*self.N+1,raw.shape[2]))
        c=h.wall_data(u,self.H)
        return self.fit(lambda y:raw_eval(c,y,self.H,h.pol))

    def from_file(self,path):
        with np.load(path) as p:
            if 'raw' in p:
                return self.from_raw(p['raw'])
        d,x,_,_=read(path)
        return self.transfer(d,x)

    def evaluate(self,x,y):
        y=np.asarray(y)
        v=np.zeros((3,self.angles.c,len(y)))
        ix=np.searchsorted(self.points[1:],y,side='left')
        for j,(sl,e) in enumerate(self.elements):
            k=np.flatnonzero(ix==j)
            if k.size:
                v[:,:,k]=np.array(e.evaluate(x[sl],y[k]))
        if self.free:
            v[0,0,y>self.H]=x[-1]
        return v

    def transfer(self,d,x,scale=1.):
        h=self.angles
        v=np.array([d.angles.resize.get(g,-1) for g in h.tags])
        def fn(y):
            w=d.evaluate(x,y*scale)[:,v]
            w[:,v<0]=0
            if scale!=1.:
                w[1]*=scale
                w[2]*=scale**(1+h.pol.astype(int))[:,None]
            return w
        return self.fit(fn)

    def residual(self,x,S,omega=0.):
        b=np.zeros(self.size)
        for sl,e in self.elements:
            b[sl]+=e.residual(x[sl],S,omega)
        return b

    def gradient(self,x):
        b=np.zeros(self.size)
        for sl,e in self.elements:
            b[sl]+=e.stiffness(x[sl])
        return b

    def newton(self,x,S,omega=0.,limit=16,tol=2.e-8,refresh=3,verbose=False):
        import time
        x=x.copy()
        t=time.monotonic()
        pre=None
        for j in range(limit+1):
            f=self.residual(x,S,omega)
            err=la.norm(f)
            if verbose:
                print('step',j,'err %.4g'%err,'time %.3f'%(time.monotonic()-t),flush=True)
            if err<tol:
                self.iterations=j
                self.err=err
                return x
            if j==limit or not err<1.e9:
                raise ArithmeticError(f'nonlinear residual {err:g}')
            if not j%refresh:
                pre=None
                pre=Factor(self,x,S,omega)
            x-=pre.solve(f)

    def profiles(self,x):
        y=[];w=[];u=[]
        for sl,e in self.elements:
            y.append(e.y)
            w.append(e.g.w)
            u.append(e.velocity(x[sl]))
        return np.concatenate(y),np.concatenate(w),np.concatenate(u,axis=-1)

    def diagnostics(self,x,S):
        h=self.angles
        y,w,u=self.profiles(x)
        uv=np.sum(u[0]*u[1],axis=0)
        en=(u**2)@w
        e=en.sum(0)
        wave=h.m!=0
        X=np.sqrt(e[wave].sum())
        radial=(u[:,1:]**2).sum((0,1))
        width=np.sqrt((radial*y*y)@w/(radial@w))
        W=-w@uv
        shear=S if self.free else S+W/self.H
        maxv=np.max(abs(u[0,0]))
        tail=np.max(np.sqrt(radial[y>=.8*self.H]))
        return np.array([shear,W,np.sqrt(e[1:].sum()),X,np.sqrt(e[abs(h.m)==h.M].sum()),
                         width,maxv,tail])

    def save(self,path,x,S,omega=0.):
        np.savez(path,x=x,S=S,omega=omega,a=self.a,b=self.b,M=self.M,N=self.N,L=self.L,
                 points=self.points,free=self.free)


def read(path):
    with np.load(Path(path)) as p:
        v=p['L']
        L=int(v) if not v.ndim else v.tolist()
        d=Channel(int(p['M']),int(p['N']),L,p['points'],float(p['a']),float(p['b']),bool(p['free']))
        return d,p['x'],float(p['S']),float(p['omega'])
