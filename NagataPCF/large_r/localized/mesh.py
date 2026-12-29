"""Changing angular resolution across elements. Numerical proposals only."""
from functools import cached_property
import numpy as np
from .angles import Angles
from .channel import Channel
from .elements import Element


def common(h,a):
    """Tags in a as indices into the larger h."""
    return np.array([h.resize[t] for t in a.tags])


class Mesh(Channel):
    """Each harmonic is continued by zero beyond its last element."""
    def __init__(self,points,M,N,L,a=.75,b=1.5,free=True,anti=False,plain=False):
        self.a,self.b,self.free=a,b,free
        self.anti=bool(anti)
        self.plain=bool(plain)
        self.points=np.array(points,dtype=float)
        assert self.points[0]==0. and (np.diff(self.points)>0).all()
        self.H=self.points[-1]
        self.cuts=np.stack(np.broadcast_arrays(M,N,L,np.diff(self.points)*0)[0:3],1).astype(int)
        self.M,self.N,self.L=self.cuts.max(0)
        assert np.all(np.diff(self.cuts[:,:2],axis=0)<=0)
        self.elements=[]
        self.faces=[]
        offset=0
        angles={}
        for j,(r,t) in enumerate(zip(self.points,self.points[1:])):
            m,n,l=self.cuts[j]
            if (m,n) not in angles:
                angles[m,n]=Angles(m,n,a,b,anti=anti,plain=plain)
            h=angles[m,n]
            if j==0:
                self.angles=h
            start=h.at_origin if j==0 else None
            if j+1==len(self.cuts):
                end=np.zeros(h.nd,bool)
                end[0]=free
            else:
                u,v=self.cuts[j+1,:2]
                end=((abs(h.m)<=u)&(h.n<=v))[h.face]
            e=Element(h,r,t,l,start,end)
            self.elements.append((slice(offset,offset+e.size),e))
            self.faces.append(common(self.angles,h))
            offset+=e.free
        self.size=offset+int(free)

    def fit(self,fn):
        z=np.empty(self.size)
        for (sl,e),idx in zip(self.elements,self.faces):
            z[sl]=e.fit(lambda y:fn(y)[:,idx])
        return z

    def evaluate(self,x,y):
        y=np.asarray(y)
        v=np.zeros((3,self.angles.c,len(y)))
        j=np.searchsorted(self.points[1:],y,side='left')
        for i,((sl,e),idx) in enumerate(zip(self.elements,self.faces)):
            k=np.flatnonzero(j==i)
            if k.size:
                v[:,idx[:,None],k]=np.array(e.evaluate(x[sl],y[k]))
        if self.free:
            v[0,0,y>self.H]=x[-1]
        return v

    def coordinates(self):
        """Global angular index, element or joint, local Legendre order (+2),
        with 0 and 1 denoting endpoint value and slope."""
        tags=np.empty((self.size,3),int)
        for j,((sl,e),idx) in enumerate(zip(self.elements,self.faces)):
            i,t=np.divmod(e.which,e.L+4)
            tags[sl,0]=idx[i]
            tags[sl,1]=j+((t==2)|(t==3))
            tags[sl,2]=np.where(t<2,t,t-2)
        return tags.T

    def restrict(self,d):
        """Map coordinates on a coarser mesh d to rows in this mesh."""
        assert np.array_equal(self.points,d.points)
        n=len(self.points)
        def code(i,j,t):
            return (i*n+j)*(self.L+2)+t
        out=np.full(self.angles.c*n*(self.L+2),-1,int)
        out[code(*self.coordinates())]=np.arange(self.size)
        i,j,t=d.coordinates()
        v=out[code(common(self.angles,d.angles)[i],j,t)]
        assert (v>=0).all() and np.unique(v).size==d.size
        return v

    def profiles(self,x):
        u=[]
        for (sl,e),idx in zip(self.elements,self.faces):
            a=np.zeros((3,self.angles.c,len(e.y)))
            a[:,idx]=e.velocity(x[sl])
            u.append(a)
        return (np.concatenate([e.y for sl,e in self.elements]),
                np.concatenate([e.g.w for sl,e in self.elements]),
                np.concatenate(u,axis=-1))

    @cached_property
    def diagonal(self):
        r=np.zeros(self.size)
        for sl,e in self.elements:
            r[sl]+=e.restrict(np.diagonal(e.stiff,axis1=1,axis2=2))
        return np.sqrt(r)

    def save(self,path,x,S,omega=0.):
        np.savez(path,x=x,S=S,omega=omega,a=self.a,b=self.b,cuts=self.cuts,
                 points=self.points,free=self.free)


def readmesh(filename):
    with np.load(filename) as p:
        d=Mesh(p['points'],*p['cuts'].T,float(p['a']),float(p['b']),bool(p['free']))
        return d,p['x'],float(p['S']),float(p['omega'])


def nested(M,N,L,stop=24,a=.75,b=1.5):
    y=np.array([0,.25,.5,.75,1,1.25,1.5,2,2.5,3,3.5,4,5,6,7,8,10,12,14,16,18,
                20,22,24,26,28,30,32,35,38,42],float)
    k=np.flatnonzero(y==stop).item()
    # Increase the cut before the expected cutoff for the harmonics retained.
    m=np.array([M,M,M,M,M,28,22,16,12,11,10,9,8,7,6,5,4,4,3,3,3,3,3,3,3,3,3,3,3,3])
    n=np.array([N,N,N,N,N,32,27,21,16,14,12,10,9,7,6,5,4,4,3,3,3,3,3,3,3,3,3,3,3,3])
    return Mesh(y[:k+1],np.minimum(M,m[:k]),np.minimum(N,n[:k]),L,a,b)
