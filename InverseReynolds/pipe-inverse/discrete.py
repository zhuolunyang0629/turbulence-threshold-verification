"""Nonrigorous test meshes and one-dimensional matrix assembly for proposals."""
from pilot import *
import pipe_profile as prof
from bounds import A,B,EPS
from large_r.localized.mesh import common as map_ang
from large_r.localized.elements import pieces
from large_r.localized.angles import trig
from observ import load,rules,textures
from collections import Counter
import resource
import numpy as np


def mem():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

def trial(base, M=18, N=20, L=11, H=64., edge=32, extra=0, low=False, trace_order=0):
    """Adapt the two horizontal truncations on the fixed radial mesh."""
    orders=dict(rules(load()))
    def local(l,r):
        t=min(abs(l),abs(r))
        if r<=0:
            # m,n clipped in the radial exterior, except for axial means.
            cuts=[(1.5,M,N),(3,17,20),(4,16,19),
                  (5,10,19),(6,7,18),(8,5,17),(10,4,16),
                  (12,3,14),(14,3,11),(20,2,8),(26,2,6),
                  (30,1,6),(34,1,5),(48,0,4),(64,0,4),(128,0,3),
                  (256,0,2),(np.inf,0,2)]
        else:
            cuts=[(1.5,M,N),(2.5,17,18),(3.5,16,15),(4,14,10),
                  (5,9,9),(6,8,7),(6.5,7,6),(7,6,4),(7.2,6,3),
                  (7.28,5,2),(7.3125,4,1),(np.inf,M,0)]
        a,b=next((a,b) for u,a,b in cuts if t<u)
        m=min(M,a+extra if a else 0)
        n=min(N,b+extra if b else 0)
        if r>7.3125:
            n=0
            m=min(m,4+extra)
        # The axial mean may require larger n on the left. Additional
        # modes there are handled using variable-width solves below.
        if not low and -12<=l<-1.5:
            n=max(n,edge)
        p=L if low else max(L,orders.get((l,r),0))
        if trace_order and -12.<=l<-8.:
            p=max(p,trace_order)
        if trace_order and -14.<=l<-12.:
            p=max(p,trace_order//2)
        return m,n,p
    # Need not use a monotone mesh in the numerical proposals.
    def mesh(d,left):
        z=d.points[d.points<=H]
        q=np.array([local(-t,-s) if left else local(s,t) for s,t in zip(z,z[1:])])
        return Mesh(z,*q.T,A,B)
    d,r=mesh(base.original,True),mesh(base.right_mesh,False)
    p=Annulus(d,EPS,right_mesh=r)
    p.update(EPS,base.speed)
    return p


def usage(p):
    print("ndof",p.size,"max width",max(e.size for _,e in p.elements),
          "dense factor GiB",round(8*sum(e.size**2 for _,e in p.elements)/2**30,3),
          "quadrature",sum(e.h.c*len(e.y) for _,e in p.elements),
          "memory",mem(),flush=True)


def variables(p, low=None):
    """For each harmonic m,n yield ordered pairs of global coefficient indices."""
    for sl,e in p.elements:
        ci=np.full(e.dims,-1,np.int32)
        ci.ravel()[e.which]=np.arange(sl.start,sl.stop,dtype=np.int32)
        def indices(m,n):
            def get(mu):
                if n:
                    slots=[False,True]
                else:
                    slots=[m!=0 and m%2==0]
                return np.stack([ci[e.h.resize[mu,n,g]] for g in slots])
            ri=get(m)
            return np.stack((ri,get(-m) if m else np.full_like(ri,-1)),axis=-1).reshape(-1,2)
        modes={}
        for m in range(e.h.M+1):
            for n in range(e.h.N+1):
                if low is not None and m<=low[0] and n<=low[1]:
                    continue
                modes[m,n]=indices(m,n)
        yield sl,e,modes


def mode_basis(e,tags,rule=None):
    """Positive m stands for the cos coefficient plus i times the sin.

    Return [u, gradient] in physical variables. Potential order is toroidal,
    then poloidal for positive angular index. In the zero angular mode it
    is toroidal on odd axial modes and the double primitive on even modes.
    """
    group=np.array(tags)
    m,n=group.T
    pol=bool(n[0] or (m[0] and m[0]%2==0))
    tor=bool(n[0] or not pol)
    assert np.all((n!=0)==(n[0]!=0))
    if not n[0]:
        assert np.all(((m!=0)&(m%2==0))==pol)
    rule=e.g if rule is None else rule
    r=rule.x*e.rad+e.mid
    J=(1.-EPS*r)[None,:,None]
    p,q=(m*A)[:,None,None],(n*B)[:,None,None]
    k=np.hypot(p,q)
    k=np.where(k>0,k,1.)
    tau=((-1.)**m)[:,None,None]
    L=e.L+4
    N=L*(int(tor)+int(pol))
    u=np.zeros((len(m),3,len(J[0]),N),complex)
    du=np.zeros_like(u)
    for v,b in [(u,rule.B),(du,rule.D)]:
        if tor and pol:
            v[:,0,:,:L]=q/k*b[0]
            v[:,2,:,:L]=1j*tau*p/k*b[0]
        elif tor:
            v[m==0,0]=b[0]
            v[m!=0,2]=b[0]
        if pol:
            v[:,0,:,-L:]=-1j*p/k*b[2]
            v[:,1,:,-L:]=k*b[1]
            v[:,2,:,-L:]=-tau*q/k*b[2]
    skip=(m==0)&(n==0)
    u[~skip,:2]/=J[:,None]
    du[~skip,:2]=(du[~skip,:2]+EPS*u[~skip,:2])/J[:,None]
    G=np.stack((-1j*p[:,None]*u,du,np.zeros_like(u)),axis=2)
    G[:,0,2]=(-tau*q*u[:,0])/J
    G[:,1,2]=(-tau*q*u[:,1]+EPS*u[:,2])/J
    G[:,2,2]=(tau*q*u[:,2]-EPS*u[:,1])/J
    return u,G


def axial_block(e,tags,U,rule=None,metric=False,shift=None):
    """Galerkin map excluding the nonconstant velocity and the phase pin."""
    g=e.g if rule is None else rule
    v,G=mode_basis(e,tags,g)
    L=v.shape[0]
    B=(1.-EPS*(e.mid+e.rad*g.x))*g.w
    def inner(x,y):
        return (x.conj().reshape(L,-1,x.shape[-1]).swapaxes(-1,-2)@
            y.reshape(L,-1,y.shape[-1]))
    K=inner(G,G*B[:,None])
    if metric:
        return K
    if shift is not None and shift!=0.:
        S=shift*np.asarray(tags)[:,0]*A
        G0=S[:,None]*np.exp(-.6*e.y**2)
        K+=inner(v,v*(B*G0)[:,None,:,None])
    F=G[:,:,0]+G[:,0,:]
    return K-inner(F,v*(U*B)[:,None])


def test_blocks(name="axis5"):
    p,x,S=data(name)
    rng=np.random.default_rng(42)
    err=0.
    for j,(sl,e,items) in enumerate(variables(p)):
        if j%7 and e.r!=prof.AXIS and e.l!=0:continue
        y=np.zeros_like(x[sl])
        c=e.local(x[sl])
        c[1:]=0
        y[:]=e.restrict(c)
        U=c[0]@e.g.B[0].T+S*e.y*(1-.5*EPS*e.y)+p.speed
        AA=e.matrix(y,S)
        if e.phase is not None:
            AA[e.phase,e.phase]-=e.beta
        z=rng.normal(size=len(y))
        t=AA@z
        f=np.zeros_like(z)
        for tag,k in items.items():
            w=np.where(k>=0,z[np.maximum(k-sl.start,0)],0.)
            A0=axial_block(e,[tag],U)[0]
            val=A0@(w[:,0]+1j*w[:,1])
            f[k[k>=0]-sl.start]=np.stack((val.real,val.imag),-1)[k>=0]
        d=la.norm(f-t)/la.norm(t)
        err=max(err,d)
        if d>1.e-10:
            print("error",e.l,d)
    print("axial block error",err)


def index_panels(mesh):
    return {(e.l,e.r):(sl,e) for sl,e in mesh.elements}


class Base:
    """Legendre coefficients of a specified velocity. Shift in the axial mean."""
    def __init__(self,path='dyadic5',H=256.,verbose=False):
        if isinstance(path,str) and not path.endswith('.npz'):
            path=PATH/(path+'.npz')
        p,c,s,bits=prof.read_dyadic(path,lean=True)
        self.p=p
        self.S=prof.S0
        self.data={}
        for sl,e in p.elements:
            if e.r<=-H:continue
            f=prof.Slab(e,c[sl],s,bits)
            C=f.V.decimal()
            nu=np.sqrt((1+(f.h.m!=0))*(1+(f.h.n!=0)))
            C/=nu[None,:,None]
            C[0,0]=0
            self.data[e.l,e.r]=(f.h,C,f.U.decimal())
        if verbose:
            print("base",p.size,"s",p.speed,"mem",mem(),flush=True)

    def vals(self,e,g=None):
        h,C,ax=self.data[e.l,e.r]
        if g is None:
            g=e.g
        P=np.polynomial.legendre.legvander(g.x,C.shape[-1]-1).T
        return h,C@P,ax@P[:len(ax)]


def low_solve(p,base):
    """Reuse the annular block-Thomas factorization on a small subspace."""
    for sl,e in p.elements:
        h,C,ax=base.vals(e)
        z=np.zeros((3,e.h.c,len(ax)))
        for j,tag in enumerate(e.h.tags):
            k=h.resize.get(tag)
            if k is not None:
                z[:,j]=C[:,k]
        z[0,0]=ax
        e.numerical_velocity=z
    from curved import CurvedElement
    # CurvedElement can be assembled with an external Fourier velocity. The
    # copied formula is needed because the solver samples x rather than z.
    for sl,e in p.elements:
        e.matrix=lambda *args,e=e,**kw: low_matrix(e)
    return Factor(p,np.zeros(p.size),0.)


def low_matrix(e):
    from curved import make_table
    h=e.h
    T=make_table(h.M,h.N,h.a,h.b)
    c,n=e.dims
    u=e.numerical_velocity.reshape(3*c,-1)
    A=np.zeros((c*c,n*n))
    for (s,t,r,p,d),X in T.conv.items():
        W=u*(e.eps**d*e.J**p)
        A+=X@(W@e.g.product[s,t,r])
    K=A.reshape(c,c,n,n)
    for (s,t,r,b,p,d),(i,j,f) in T.stiff.items():
        V=(e.g.D if r else e.g.B)[s]
        W=(e.g.D if b else e.g.B)[t]
        C=V.T@((e.g.w*e.eps**d*e.J**p)[:,None]*W)
        K[i,j]+=f*C
    A=K.transpose(0,2,1,3).reshape(c*n,c*n)[np.ix_(e.which,e.which)]
    if e.phase is not None:
        A[e.phase,e.phase]+=e.beta
    return A


def group_ids(e,items):
    """The same number of left and right traces per group."""
    groups=defaultdict(list)
    for tag,v in items.items():
        m,n=tag
        k=np.nonzero(v[:,0]>=0)[0]
        u=k%(e.L+4)
        l=k[u<2]
        r=k[(u>=2)&(u<4)]
        b=k[u>=4]
        groups[(n>0,m>0,m%2 if not n else 0,len(l),len(r))].append((tag,np.r_[l,b,r]))
    for key,vals in groups.items():
        order=vals[0][1]
        assert all(np.array_equal(z,order) for tag,z in vals)
        yield key,[t for t,z in vals],order


def blocks(p,base,low=None,metric=False,chunk=32):
    for sl,e,items in variables(p):
        _,_,U=base.vals(e)
        if low is not None:
            inside,outside={},{}
            for (m,n),v in items.items():
                target=inside if (m<=low[0] and n<=low[1]) else outside
                target[m,n]=v
            sets=[(True,inside),(False,outside)]
        else:
            sets=[(False,items)]
        for small,active in sets:
            for (_,both,_,nl,nr),tags,order in group_ids(e,active):
                for i in range(0,len(tags),chunk):
                    g=tags[i:i+chunk]
                    I=np.stack([items[t][order] for t in g])
                    X=axial_block(e,g,U,metric=metric,shift=None if small else getattr(p,'guess_shift',0.))
                    X=X[:,order[:,None],order].conj().transpose(0,2,1).copy()
                    if small and (1,0) in g and e.phase is not None and not metric:
                        j=g.index((1,0))
                        # The border is only on the imaginary part, handled
                        # separately in the low operator application.
                    yield e,small,nl,nr,g,I,X


class Pencils:
    def __init__(self,p,base,low,store=True):
        self.p=p
        self.low=low
        self.data=[]
        self.D=[]
        tau={}
        size=0
        self.low_idx=[]
        st=monotonic()
        for e,small,nl,nr,g,I,X in blocks(p,base,low):
            if small:
                self.D.append((I,np.ascontiguousarray(X)))
                size+=I.nbytes+X.nbytes
                self.low_idx.append(I)
            else:
                if nl:
                    X[:,:nl,:nl]+=np.stack([tau.pop(t) for t in g])
                nf=I.shape[1]-nr
                F=np.linalg.inv(X[:,:nf,:nf])
                R=F@X[:,:nf,nf:]
                B=np.ascontiguousarray(X[:,nf:,:nf])
                if nr:
                    a=X[:,nf:,nf:]-B@R
                    tau.update(dict(zip(g,a)))
                self.data.append((I,F,R,B))
                size+=I.nbytes+F.nbytes+R.nbytes+B.nbytes
        assert not tau
        self.indices=np.unique(np.concatenate([t.ravel() for t in self.low_idx]))
        self.indices=self.indices[self.indices>=0]
        self.storage=size
        self.time=monotonic()-st
        if store:
            print("pencils",p.size,"low",len(self.indices),"steps",len(self.data),"size MB",size//2**20,"time",round(self.time,2),"mem",mem(),flush=True)


    @staticmethod
    def group_read(I,z):
        y=z[I[:,:,0]]
        return y+1j*z[I[:,:,1]] if I[0,0,1]>=0 else y

    @staticmethod
    def group_put(I,z,y):
        if I.size:
            z[I[:,:,0]]=y.real
            if I[0,0,1]>=0:
                z[I[:,:,1]]=y.imag

    def applylow(self,z):
        out=np.zeros_like(z)
        for I,D in self.D:
            w=D@self.group_read(I,z)
            out[I[:,:,0]]+=w.real
            if I[0,0,1]>=0:
                out[I[:,:,1]]+=w.imag
        out[self.p.phase]+=self.p.beta*z[self.p.phase]
        return out

    def solvehigh(self,b):
        z=b.copy()
        for I,F,R,B in self.data:
            n=F.shape[1]
            y=self.group_read(I,z)
            w=F@y[:,:n]
            self.group_put(I[:,:n],z,w)
            if I.shape[1]>n:
                self.group_put(I[:,n:],z,y[:,n:]-B@w)
        for I,F,R,B in reversed(self.data):
            n=F.shape[1]
            if I.shape[1]>n:
                t=I[:,:n]
                self.group_put(t,z,self.group_read(t,z)-R@self.group_read(I[:,n:],z))
        return z


def index_restrict(p,q):
    # q and p have the same polynomial order and heights.
    ids=np.full(q.size,-1,np.int32)
    for (sl,e),(tt,f) in zip(p.elements,q.elements,strict=True):
        assert (e.l,e.r)==(f.l,f.r)
        I=np.full(e.dims,-1,np.int32)
        I.ravel()[e.which]=np.arange(sl.start,sl.stop,dtype=np.int32)
        ids[tt]=f.restrict(I[map_ang(e.h,f.h),:f.L+4])
    assert np.min(ids)>=0
    return ids


def test_pencils(p,base,low):
    t=monotonic()
    P=Pencils(p,base,low)
    rng=np.random.default_rng(20261222)
    v=rng.normal(size=(p.size,2))
    t=monotonic()
    y=P.solvehigh(v)
    print("solve",monotonic()-t)
    t=monotonic()
    g=P.applylow(y)
    print("applylow",monotonic()-t,flush=True)
    b=np.zeros_like(v)
    for e,small,nl,nr,tags,I,K in blocks(p,base,low):
        z=K@P.group_read(I,y)
        b[I[:,:,0]]+=z.real
        if I[0,0,1]>=0:b[I[:,:,1]]+=z.imag
    b[p.phase]+=p.beta*y[p.phase]
    v[P.indices]=g[P.indices]
    print("error",la.norm(b-v)/la.norm(v),"low",la.norm(g[P.indices]-b[P.indices]),"mem",mem(),flush=True)

