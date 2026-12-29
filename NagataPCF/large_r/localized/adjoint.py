"""Check compact adjoint actions with all generated angular and wall moments."""
from functools import lru_cache
from math import sqrt
from dataclasses import dataclass
import numpy as np
from src.rig.energy import check
from src.rig.roll import Ball,inflate,norm,U,transpose
from src.rig.adjoint_grid import Horizontal
from src.rig.planes import Planes
from .angles import Angles
from .mesh import common
from .rational import raw_texture,differentiate,unit
from .adjoint_tables import at_grid,wall,stiffness,stiff_error,matrix_error


def magnitude(x):
    check(x.size<=10**8,'size of norm sum')
    return float(inflate(np.sqrt(np.sum(x*x)+1.e-280),x.size))


def packed(h,nf,i,x,z,mode,phase):
    """Invert the phase convention of planes.c. The same signed permutation
    is used to unpack its output, since that map is a transpose.
    """
    a=abs(x)
    b=abs(z)
    odd=np.full_like(a,int(mode)) if h.plain else (mode+h.anti+a)%2
    check(np.all((z==0)|((z<0)==odd)) and not np.any((z==0)&(odd==1)),
          'invalid z index')
    row=(x<0).astype(int)
    d=phase+odd
    c=(row+d)%2
    sign=(1-2*(((d+1-row)%4)>=2))*(1-2*row)
    idx=2*(((h.N+1)*a+b)*nf+i)+c
    return idx,sign


def groups(h,strain):
    """List of signed, scaled partial permutations, grouped by wall shape."""
    slots={}
    def add(term,i,j,f):
        b,idx,x,z,w=term
        if strain:
            b,idx,x,z,w=differentiate(term,j,h)
            b+=3*(j==1)
            s=np.asarray(w,float)/float(unit(h)**3)
            phase=(i==1)^(j==1)
            mode=(i==2)^(j==2)
            if i==j:
                s*=2
        else:
            s=np.asarray(w,float)/float(unit(h)**2)
            phase=i!=1
            mode=i==2
        q=s!=0
        idx,x,z,s=[u[q] for u in (idx,x,z,s)]
        if not len(idx):
            return
        loc,g=packed(h,6 if strain else 3,f,x,z,mode,phase)
        a=s*g/np.where(h.k[idx]>0,h.k[idx],1.)
        check(len(idx)==len(np.unique(idx))==len(np.unique(loc)),
              'expected a partial permutation')
        slots.setdefault(b,[]).append((idx,loc,a,float(inflate(np.max(abs(a)),100))))
    row=((0,1,2),(1,3,4),(2,4,5))
    for i,parts in enumerate(raw_texture(h)):
        for term in parts:
            if strain:
                for j in range(3):
                    add(term,i,j,row[i][j])
            else:
                add(term,i,None,i)
    check(sum(len(u) for u in slots.values())<=15,'angular multiplicity')
    return slots


@lru_cache(None)
def horizontal(m,n,x,z):
    return Horizontal(int(m),int(n),int(x),int(z))


@dataclass
class Loss:
    energy:float
    stokes:float
    strain:float
    grid:float
    project:float
    assemble:float

    @property
    def defect(self):
        return self.stokes+self.strain+self.grid+self.project+self.assemble


class Panel:
    def __init__(self,e,b,c,S,*,free_speed=False):
        self.e=e
        h=e.h
        check(h.plain==b.h.plain,'spanwise reflection')
        f=self.h=Angles(h.M+b.h.M,h.N+b.h.N,h.a,h.b,anti=h.anti,plain=h.plain)
        self.map=common(f,h)
        K=self.K=int(e.L+b.L+7)
        check(e.l==b.l and e.r==b.r,'base and test partitions')
        # The full product is represented. The trial basis is also sampled
        # in the same grid, and all horizontal transforms are isometries
        # on the subspaces allowed by the symmetry.
        nx=4*(f.M//2+1)
        nz=f.N+1
        self.anti=h.anti
        self.plain=h.plain
        self.left=horizontal(h.M,h.N,nx,nz)
        self.right=horizontal(f.M,f.N,nx,nz)
        self.base,self.err=at_grid(b,c,S,K,int(nx),int(nz))
        self.limit=float(inflate(np.max(abs(self.base))+self.err,100))
        self.stiff,self.r=stiffness(h,e.rad,e.L,K)
        W=wall(e.rad,e.L,K)
        self.strain=[(W[i].x.T.copy(),matrix_error(transpose(W[i])),q)
                     for i,q in groups(h,True).items()]
        Y=wall(e.rad,K,K)
        self.back=[(Y[i].x,matrix_error(Y[i]),norm(Y[i]),q)
                   for i,q in groups(f,False).items()]
        tr=2.5 if h.anti else (2.1 if free_speed else (1.36 if h.a>=.74 else 1.9))
        if h.plain:
            # The n=0 poloidal value involves k^(-3/2), not k^(-1/2).
            tr=7.
            check(tr*h.a**3>1 and 1.9*h.a>1 and not free_speed,'poloidal trace')
        check(tr*h.a>1,'trace constant')
        self.rows=sqrt(.5+max(tr,e.l)+max(tr,e.r))
        self.force=max(1.36 if h.a>=.74 else 1.9,sqrt(.5*(e.r**2-e.l**2)))
        if free_speed:
            self.rows=sqrt(.5+max(tr,e.l+1)+max(tr,e.r+1))
            self.force=max(2.1,sqrt(.5*(e.r**2-e.l**2)+(e.r-e.l)))

    def gather(self,y):
        e=self.e
        n=y.shape[1]
        x=np.zeros((*e.dims,n))
        x.reshape(-1,n)[e.which]=y
        return x

    def project(self,native,f):
        K,n=self.K,f.shape[-1]
        w=f.transpose(0,1,2,4,3,5).reshape(-1,K,n)
        # Angular projection followed by pairing with each wall shape.
        total=0.
        r=np.zeros((self.h.c,K+4,n))
        size=magnitude(w)
        for M,err,bnd,items in self.back:
            t=np.zeros((self.h.c,K,n))
            for idx,loc,a,v in items:
                t[idx]+=a[:,None,None]*w[loc]
            gain=sum(u[3] for u in items)
            total+=gain*size*(err+128*U*bnd)
            r+=native(M,t)
        return r,total

    def strain_grid(self,native,u,size):
        h=self.e.h
        n=u.shape[-1]
        v=np.zeros((12*(h.M+1)*(h.N+1),self.K,n))
        error=0.
        for B,err,items in self.strain:
            t=native(B,u)
            gain=sum(u[3] for u in items)
            error+=gain*(err*size+128*U*magnitude(t))
            for idx,loc,a,g in items:
                v[loc]+=a[:,None,None]*t[idx]
        v=v.reshape(h.M+1,h.N+1,6,2,self.K,n)
        return v.transpose(0,1,2,4,3,5),error

    def apply(self,native,y,b):
        """Return all dual rows, the squared energy and error allowances.

        All right-hand sides b are attached to the left vertex and interior
        slots here. A final free mean slot has zero load.
        """
        e=self.e
        u=self.gather(y)
        w=self.gather(b)
        w[:,2:4]=0.
        size=magnitude(u)
        G=native(self.stiff,u)
        er=stiff_error(u,self.r)
        Gu=G[:,:e.L+4]
        amount=float(np.sum(Gu*u))
        ge=er*size+8*U*u.size*size*magnitude(Gu)
        strain,ds=self.strain_grid(native,u,size)
        value=magnitude(strain)
        f=native.horizontal(self,strain)
        del strain
        dx=max(getattr(self,'xerr',0.),self.left.error,self.right.error)
        check(dx<1.e-7,'trigonometric table error')
        # Two transforms in each direction and a 3 by 3 multiply.
        dg=(3*self.err+4*self.limit*(5*dx+64*U))*value
        z,dz=self.project(native,f)
        dg*=self.force
        ds*=3*self.limit*self.force
        add=16*U*(magnitude(G)+magnitude(w)+magnitude(z))
        z[self.map]+=G
        z[self.map,:e.L+4]-=w
        loss=Loss(ge,self.rows*er,ds,dg,self.rows*dz,self.rows*add)
        return z,amount,loss


class Totals:
    """Interior and joint assembly in energy dual norm."""
    def __init__(self,panels,r):
        self.h=h=panels[0].h
        self.old=np.zeros((h.c,2,r))
        self.ell=np.zeros((h.c,r))
        self.interior=0.
        self.loss=np.zeros(6)
        self.energy=0.

    def joint(self,Y,new):
        h=self.h
        w=self.old+new
        self.loss[-1]+=16*U*max(3. if h.plain else 2.,sqrt(Y))*(magnitude(new)+magnitude(self.old))
        if Y==0:
            w[h.par<0,0]=0
            w[h.par>0,1]=0
        k=np.where(h.k>0,h.k,1.)
        w[0,0]*=np.sqrt(Y)
        w[h.pol,0]/=k[h.pol,None]
        self.ell+=np.sqrt((w[:,0]**2+w[:,1]**2)/k[:,None]+1.e-280)

    def add(self,p,z,c,err):
        idx=common(self.h,p.h)
        b=np.zeros_like(self.old)
        b[idx]=z[:,:2]
        self.joint(p.e.l,b)
        self.old[:]=0.
        self.old[idx]=z[:,2:4]
        self.interior+=.5*magnitude(z[:,4:])**2
        self.energy+=c
        self.loss+=np.array(list(vars(err).values()))

    def finish(self,H):
        self.joint(H,np.zeros_like(self.old))
        v=inflate(magnitude(self.ell),10000)
        r=inflate(np.sqrt(self.interior+1.e-280),10000)
        check(self.energy>=0 and np.isfinite(self.loss).all(),'energy and errors')
        E=inflate(np.sqrt(self.energy+self.loss[0]+1.e-280),10000)
        err=inflate(np.sum(self.loss[1:]),10000)
        return np.array([E,v,r,err])
