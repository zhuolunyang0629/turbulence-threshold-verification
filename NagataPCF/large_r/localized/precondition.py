"""Untrusted coarse solve plus independent advected pencils."""
from collections import defaultdict
import numpy as np
from .channel import Factor
from .mesh import Mesh


def pencils(d,period=1):
    """Group independent real phase pairs with the same trace constraints."""
    t=defaultdict(list)
    h=d.angles
    for i,(m,n,v) in enumerate(h.tags):
        if m<0 or (m+n)%period:
            continue
        inds=[i] if not m else [i,h.resize[-m,n,v]]
        k=np.flatnonzero((d.cuts[:,0]>=m)&(d.cuts[:,1]>=n))[-1]+1
        t[int(k),v,bool(m),int(h.par[i]),not(m or n)].append(inds)
    return t


def matvec(A,b,transpose):
    return np.einsum('kij,ki->kj' if transpose else 'kij,kj->ki',A,b)


class Pencils:
    def __init__(self,d,x,S,low=None,shifts=None,base=None,period=1):
        h=d.angles
        self.batches=[]
        # Assemble one coordinate lookup per interval. These are needed for
        # consistent identification of the real phases on either side.
        look=[]
        mean=[]
        for j,((sl,e),idx) in enumerate(zip(d.elements,d.faces)):
            pos=np.full((h.c,e.L+4),-1,int)
            pos[idx[e.which//(e.L+4)],e.which%(e.L+4)]=sl.start+np.arange(e.size)
            look.append(pos)
            sv,v=(sl,e) if base is None else base.elements[j]
            V=S*e.y+v.local(x[sv])[0]@e.g.B[0].T
            mean.append([M.T@((V*e.g.w)[:,None]*M) for M in e.g.B])
        for (k,P,ph,par,const),items in pencils(d,period).items():
            a=np.array(items)
            i=a[:,0]
            p=h.p[i,None,None]
            K=h.k2[i,None,None]
            own=np.zeros(len(a),bool) if low is None else (abs(h.m[i])<=low.M)&(h.n[i]<=low.N)
            # Lower-order moments have their own coarse solve. Include all
            # higher wall moments in an additive fine smoother.
            if own.all():
                continue
            a=a[~own];p=p[~own];K=K[~own];i=i[~own]
            steps=[]
            Schur=None
            for j,(sl,e) in enumerate(d.elements[:k]):
                n=e.L+4
                I=look[j][a].transpose(0,2,1).reshape(len(a),-1)
                keep=I[0]>=0
                assert ((I>=0)==keep).all()
                g=e.g
                A0,A1,A2,A3,A4=g.A
                if P:
                    G=A2+2*K*A3+K*K*A4
                    D=p*(mean[j][2]+K*mean[j][1])
                    U=A3+K*A4
                else:
                    G=A0+K*A1
                    D=p*mean[j][0]
                    U=A1
                if shifts is not None:
                    G=G+shifts(e,p,K)*U
                if ph:
                    T=np.empty((len(a),2*n,2*n))
                    T[:,0::2,0::2]=G
                    T[:,1::2,1::2]=G
                    T[:,0::2,1::2]=D
                    T[:,1::2,0::2]=-D
                else:
                    T=G
                ids=np.flatnonzero(keep)
                ends=ids[(ids//a.shape[1]>=2)&(ids//a.shape[1]<4)]
                inside=ids[ids//a.shape[1]>=4]
                begin=ids[ids//a.shape[1]<2]
                v=np.r_[begin,inside,ends]
                T=T[:,v[:,None],v]
                if Schur is not None:
                    T[:,:len(begin),:len(begin)]+=Schur
                r=len(begin)+len(inside)
                if j==k-1:
                    r=len(v)
                A=np.linalg.inv(T[:,:r,:r])
                E=A@T[:,:r,r:]
                B=T[:,r:,:r].copy()
                Schur=T[:,r:,r:]-B@E
                steps.append((I[:,v[:r]],I[:,v[r:]],A,E,B))
            self.batches.append(steps)
        self.wall=[]
        if low is not None:
            for j,(sl,e) in enumerate(d.elements):
                mask=(abs(h.m)<=low.M)&(h.n<=low.N)
                c=low.cuts[j,2]
                if c>=e.L:
                    continue
                loc=look[j][:,4+c:]
                ids=np.flatnonzero(mask&(loc[:,0]>=0))
                if len(ids):
                    self.wall.append(loc[ids])

    def solve(self,b,A=False):
        x=b.copy()
        for steps in self.batches:
            for i,j,Q,E,B in steps:
                if A:
                    x[j]-=matvec(E,x[i],True)
                else:
                    v=matvec(Q,x[i],False)
                    x[i]=v
                    x[j]-=matvec(B,v,False)
            for i,j,Q,E,B in reversed(steps):
                if A:
                    x[i]=matvec(Q,x[i]-matvec(B,x[j],True),True)
                else:
                    x[i]-=matvec(E,x[j],False)
        return x


class TwoLevel:
    def __init__(self,d,x,S,coarse=(3,5,7),shifts=None,base=None):
        low=Mesh(d.points,*np.minimum(d.cuts,coarse).T,d.a,d.b,d.free,anti=d.anti)
        self.idx=d.restrict(low)
        self.pencils=Pencils(d,x,S,low,shifts,base=base)
        if base is None:
            self.coarse=Factor(low,x[self.idx],S)
        else:
            pre=Mesh(d.points,*low.cuts.T,d.a,d.b,d.free)
            u=x[base.restrict(pre)]
            V=[e.velocity(u[sl]) for sl,e in pre.elements]
            self.coarse=Factor(low,None,S,external=V)
        # Diagonal relaxation on higher interior moments of the coarse modes.
        self.diag=d.diagonal**2

    def solve(self,b,A=False):
        x=self.pencils.solve(b,A)
        x[self.idx]=(self.coarse.adjoint if A else self.coarse.solve)(b[self.idx])
        for i in self.pencils.wall:
            x[i]/=self.diag[i]
        return x
