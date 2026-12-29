"""Annular pipe Galerkin search, using an axial translation border.

Exploratory floating point. Finite artificial boundaries, no certification.
The angular velocity frame is (axial, inward, positive azimuthal). Fields
are periodic in x,z with wavenumbers a,b; a physical angular mode requires
b/eps integer at the final point. The exact axial mean is unrestricted
except at Y=0. The opposite mean value fixes the wave speed afterwards.
"""
from annulus import *
from large_r.localized.angles import products as trig_products
from large_r.localized.channel import Channel
from large_r.localized.elements import rule
from collections import defaultdict
import scipy.sparse as sp

def basis_lists(h):
    vel=[[] for k in range(3)]
    grad=[[[] for k in range(3)] for j in range(3)]
    # (shape,polarization rows,x,z,factor,J inverse exponent,Y derivative,eps power)
    for i,parts in enumerate(h.texture):
        for s,k,m,n,f in parts:
            for test in (k==0,k!=0):
                if not np.any(test):continue
                I,X,Z,F=(p[test] for p in (k,m,n,f))
                p=int(i<2 and I[0]!=0)
                v=(s,I,X,Z,F)
                vel[i].append((*v,p,0,0))
                for j in range(3):
                    t=h.grad(v,j)
                    if np.any(t[-1]!=0):
                        grad[i][j].append((*t,p+int(j==2),int(j==1),0))
                if p:
                    grad[i][1].append((*v,p+1,0,1))
                if i>0:
                    grad[3-i][2].append((s,I,X,Z,(2*i-3)*F,p+1,0,1))
    return vel,grad

class AngularTable:
    def __init__(self,h):
        self.h=h
        vel,grad=basis_lists(h)
        conv=defaultdict(lambda:[[],[],[]])
        stiff=defaultdict(lambda:[[],[],[]])
        px,cx=trig_products(h.M)
        pz,cz=trig_products(h.N)
        c=h.c
        def nonlinear(t,w,k):
            a,I,x,z,f,p,d,g=t
            b,J,r,s,u,q,e,l=w
            rows=I[:,None]*c+J
            X,Z=packed(x)[:,None],packed(z)[:,None]
            R,T=packed(r),packed(s)
            A=conv[a,b,d,1-p-q,g+l]
            for m in range(2):
                F=-cx[m,X,R]*f[:,None]*u
                C=k*c+h.nz*px[m,X,R]
                for n in range(2):
                    W=F*cz[n,Z,T]
                    col=C+pz[n,Z,T]
                    keep=W!=0
                    A[0].append(rows[keep].astype(np.int32))
                    A[1].append(col[keep].astype(np.int32))
                    A[2].append(W[keep])
        def linear(t,w):
            a,I,x,z,f,p,d,g=t
            b,J,r,s,u,q,e,l=w
            idx,jdx=np.where((x[:,None]==r)&(z[:,None]==s))
            if not idx.size:return
            A=stiff[a,b,d,e,1-p-q,g+l]
            A[0].append(I[idx])
            A[1].append(J[jdx])
            A[2].append(f[idx]*u[jdx])
        for i in range(3):
            for j in range(3):
                for t in grad[i][j]:
                    for w in grad[i][j]:
                        linear(t,w)
                    for w in vel[i]:
                        nonlinear(t,w,j)
                    for w in vel[j]:
                        nonlinear(t,w,i)
        self.conv={}
        self.stiff={}
        for key,(I,J,V) in conv.items():
            A=sp.coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),
                            shape=(c*c,3*c)).tocsr()
            A.eliminate_zeros()
            if A.nnz:
                self.conv[key]=A
        for key,(I,J,V) in stiff.items():
            A=sp.coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),
                            shape=(c,c))
            A.sum_duplicates()
            A.eliminate_zeros()
            if A.nnz:
                self.stiff[key]=(A.row,A.col,A.data[:,None,None])

@lru_cache(14)
def make_table(M,N,a,b):
    from large_r.localized.angles import Angles
    return AngularTable(Angles(M,N,a,b))

class LightRule:
    """Same scalar polynomials, with dense product tensors allocated on demand."""
    def __init__(self,r,L,order=None):
        from large_r.localized.elements import pieces
        from numpy.polynomial.legendre import leggauss
        self.r,self.L=r,L
        self.x,w=leggauss(order or ((3*L+12)//2))
        self.w=r*w
        self.B,self.D=pieces(self.x,r,L)
        self.A=[u.T@(self.w[:,None]*u) for u in
                (self.D[0],self.B[0],self.D[2],self.B[2],self.B[1])]
        self.project=[]
        for m in (self.D[0],self.D[2]):
            v=m[:,4:].T*self.w
            self.project.append(v/(v@m[:,4:]).diagonal()[:,None])
    @property
    def product(self):
        return rule(self.r,self.L,len(self.x)).product
    def fields(self,c):
        return [c@f.T for f in self.B]

@lru_cache(None)
def light_rule(rad,L):
    return LightRule(rad,L)

class CurvedElement(Element):
    def __init__(self,h,left,right,L,start,end,lean=False):
        if not lean:
            super().__init__(h,left,right,L,start,end)
            return
        self.h=h
        self.l,self.r,self.L=left,right,L
        self.rad=(right-left)/2
        self.mid=(left+right)/2
        self.g=light_rule(self.rad,L)
        self.y=self.g.x*self.rad+self.mid
        self.dims=(h.c,L+4)
        self.ids=np.arange(h.c*(L+4)).reshape(self.dims)
        t=(L+4)*h.face+h.slope
        self.which=np.r_[t[start],self.ids[:,4:].ravel(),t[end]+2]
        self.na,self.nb=int(start.sum()),int(end.sum())
        self.size=self.which.size
        self.free=self.size-self.nb
        self.center=slice(self.na,self.free)
        self.stiff=None
    phase=None
    beta=0.
    speed=0.
    def setup(self,eps):
        self.eps=eps
        self.J=1.-eps*self.y
        if np.min(self.J)<=0:raise ValueError('axis crossing')

    def matrix(self,x,S,omega=0.,**kwargs):
        h=self.h
        T=make_table(h.M,h.N,h.a,h.b)
        c,n=self.dims
        V,_=kinematics(self,x,self.eps)
        V[0,0]+=S*self.y*(1.-.5*self.eps*self.y)+self.speed
        u=V.reshape(3*c,-1)
        A=np.zeros((c*c,n*n))
        J=self.J
        for (s,t,r,p,d),X in T.conv.items():
            W=u*(self.eps**d*J**p)
            A+=X@(W@self.g.product[s,t,r])
        B=A.reshape(c,c,n,n)
        for (s,t,r,b,p,d),(i,j,f) in T.stiff.items():
            V=(self.g.D if r else self.g.B)[s]
            W=(self.g.D if b else self.g.B)[t]
            C=V.T@((self.g.w*self.eps**d*J**p)[:,None]*W)
            B[i,j]+=f*C
        A=B.transpose(0,2,1,3).reshape(c*n,c*n)[np.ix_(self.which,self.which)]
        if self.phase is not None:
            A[self.phase,self.phase]+=self.beta
        return A

    def residual(self,x,S):
        V,G=kinematics(self,x,self.eps)
        U=V[0,0].copy()+S*self.y*(1.-self.eps*.5*self.y)+self.speed
        V[0,0]=0.
        T=G-products(V,self.h)
        T[0]-=U*V
        T[:,0]-=U*V
        f=pair(self,T,self.eps)
        if self.phase is not None:
            f[self.phase]+=self.beta*x[self.phase]
        return f

class Annulus(Channel):
    def __init__(self,d,eps=0.,beta=1000.,quad=None,inner=None,right_mesh=None):
        self.a=d.a
        self.b=d.b
        self.M=d.M
        self.N=d.N
        self.L=d.L
        self.angles=d.angles
        self.H=d.H
        if right_mesh is None:
            self.inner=d.H if inner is None else inner
            n=np.flatnonzero(d.points==self.inner).item()
            right_mesh=Mesh(d.points[:n+1],*d.cuts[:n].T,d.a,d.b)
        self.inner=right_mesh.H
        self.right_mesh=right_mesh
        self.points=np.r_[-d.points[:0:-1],right_mesh.points]
        self.original=d
        self.beta=beta
        self.elements=[]
        p=0
        halves=d.elements[::-1]+right_mesh.elements
        for j,(sl,e) in enumerate(halves):
            h=e.h
            def mask(k):
                if k<0 or k==len(halves):
                    return np.arange(h.nd)==0
                t=halves[k][1].h
                return ((abs(h.m)<=t.M)&(h.n<=t.N))[h.face]
            left,right=mask(j-1),mask(j+1)
            ll,rr=self.points[j:j+2]
            if ll==0:
                left[0]=False
            if rr==0:
                right[0]=False
            f=CurvedElement(h,ll,rr,e.L,left,right,lean=getattr(d,'lean',False))
            if quad:
                f.g=rule(f.rad,f.L,max(quad,len(f.g.x)))
                f.y=f.g.x*f.rad+f.mid
            if ll==0:
                f.phase=np.flatnonzero(f.which==(h.resize[-1,0,False]*(e.L+4))).item()
                self.phase=p+f.phase
                f.beta=beta
            self.elements.append((slice(p,p+f.size),f))
            p+=f.free
        self.size=p+1
        self.update(eps)

    def update(self,eps,speed=0.):
        self.eps=eps
        self.speed=speed
        for sl,e in self.elements:
            e.setup(eps)
            e.speed=speed

    def extend(self,x):
        d=self.original
        v=np.empty(self.size)
        n=len(d.elements)
        for j,(sl,e) in enumerate(d.elements):
            uu,g=self.elements[n-j-1]
            h=e.h
            y=e.local(x[sl])
            if n+j<len(self.elements):
                tt,f=self.elements[n+j]
                v[tt]=f.restrict(y)
            y[:,:4]=y[:,[2,3,0,1]]
            y[:,1:4:2]*=-1
            y[:,5::2]*=-1
            y*=h.par[:,None]
            v[uu]=g.restrict(y)
        return v

    def transfer(self,p,x):
        """Interpolate potentials, with zero extension beyond old boundaries."""
        v=np.empty(self.size)
        for sl,e in self.elements:
            def fn(y):
                u=np.zeros((3,e.h.c,len(y)))
                ext1=y<p.points[0]
                ext2=y>p.points[-1]
                u[0,0,ext1]=x[0]
                u[0,0,ext2]=x[-1]
                j=np.searchsorted(p.points[1:],y,side='left')
                for i in np.unique(j[~(ext1|ext2)]):
                    q,f=p.elements[i]
                    K=np.flatnonzero((j==i)&(~ext1)&(~ext2))
                    r=np.array([f.h.resize.get(t,-1) for t in e.h.tags])
                    t=np.flatnonzero(r>=0)
                    u[:,t[:,None],K]=np.array(f.evaluate(x[q],y[K]))[:,r[t]]
                return u
            v[sl]=e.fit(fn)
        return v

    def residual(self,x,S,omega=0.):
        f=np.zeros(self.size)
        for sl,e in self.elements:
            f[sl]+=e.residual(x[sl],S)
        return f

    def jacobian_action(self,x,v,S):
        f=np.zeros(self.size)
        for sl,e in self.elements:
            f[sl]+=e.matrix(x[sl],S)@v[sl]
        return f

    def obstruction(self,x):
        return -self.beta*x[self.phase]/(2*self.eps) if self.eps else np.nan

    def save(self,path,x,S):
        np.savez(path,x=x,S=S,eps=self.eps,a=self.a,b=self.b,beta=self.beta,inner=self.inner,
                 cuts=self.original.cuts,points=self.original.points,speed=self.speed,
                 right_cuts=self.right_mesh.cuts,right_points=self.right_mesh.points)

    def solve(self,x,S,tol=1.e-8,limit=20,refresh=5,verbose=False):
        t=monotonic()
        x=x.copy()
        R=None
        old=np.inf
        for j in range(limit+1):
            f=self.residual(x,S)
            err=la.norm(f)
            if verbose:
                print(j,'%.4g'%err,self.obstruction(x),x[0],x[-1],'t',monotonic()-t,flush=True)
            if err<tol:return x
            if j==limit or err>1.e7:break
            if R is None or j%refresh==0 or err>old:
                R=None
                R=Factor(self,x,S)
            old=err
            x-=R.solve(f)
        raise ArithmeticError('failed %.4g'%err)

def read_annulus(path):
    with np.load(path) as f:
        d=Mesh(f['points'],*f['cuts'].T,float(f['a']),float(f['b']))
        r=Mesh(f['right_points'],*f['right_cuts'].T,d.a,d.b) if 'right_points' in f else None
        p=Annulus(d,float(f['eps']),float(f['beta']),inner=float(f['inner']) if 'inner' in f else None,right_mesh=r)
        p.update(p.eps,float(f['speed']))
        return p,f['x'],float(f['S'])

def check(spec=(3,4,5,12),a=.75,b=1.5,S=165):
    from sample import sample
    d,x,v=sample(*spec,a,b,S)
    p=Annulus(d)
    y=p.extend(x)
    r=la.norm(p.residual(y,S))
    print('initial',p.size,r,v[0],flush=True)
    rng=np.random.default_rng(134)
    h=rng.normal(size=p.size)
    h/=la.norm(h)
    for eps in (0.,.03):
        p.update(eps)
        f=p.jacobian_action(y,h,S)
        fd=(p.residual(y+1.e-3*h,S)-p.residual(y-1.e-3*h,S))*500
        print('J discrepancy',eps,la.norm(f-fd),la.norm(f),flush=True)
    x0=y
    for eps in (1.e-5,.005,.01,.02,.03,.04,.05,.06,.07,.08):
        if eps*spec[3]>=1.:break
        p.update(eps)
        y=p.solve(y,S,verbose=True)
        print('curved',eps,p.obstruction(y),y[0],y[-1],flush=True)

if __name__=='__main__':
    check()
