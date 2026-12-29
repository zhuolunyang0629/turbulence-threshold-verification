"""Matrix-free numerical residual and tangent for large annular proposals.

The Petrov-Galerkin test space uses unweighted potentials. The weighted
trial is polynomial in physical velocity, as in pipe_profile.py.
"""
from pipe_profile import *
from scipy import fft
from large_r.localized.angles import packed as pack_frequency

def weighted_basis(e):
    """Matrices evaluating physical potential values and Y derivatives."""
    g=e.g
    if e.r==AXIS:return g.B,g.D
    J=e.J
    e0=EPS
    w=np.array([1.-e0*e.l,1.-e0*e.l,1.-e0*e.r,1.-e0*e.r]+[1.-e0*e.mid]*e.L)
    j=J[:,None]
    def T(A,q):
        v=A.copy()
        if q==4:
            v[:,0]+=q*e0/w[0]*A[:,1]
            v[:,2]+=q*e0/w[2]*A[:,3]
        return v*(j/w)**q
    t=T(g.B[0],3)
    td=T(g.D[0],3)-3*e0*t/j
    p=T(g.B[1],4)
    pd=T(g.B[2],4)-4*e0*p/j
    pdd=T(g.D[2],4)-8*e0*pd/j-20*e0**2*p/j**2
    return (t,p,pd),(td,pd,pdd)

def kinematics_fast(e,x,weighted=True):
    if weighted:
        if not hasattr(e,'trial'):
            e.trial=weighted_basis(e)
        B,D=e.trial
    else:
        B,D=e.g.B,e.g.D
    c=e.local(x)
    h=e.h
    J=e.J
    V=h.velocity([c@A.T for A in B])
    V[0,0]=c[0]@e.g.B[0].T
    d=h.velocity([c@A.T for A in D])
    d[0,0]=c[0]@e.g.D[0].T
    V[:2,1:]/=J
    d[:2,1:]=(d[:2,1:]+EPS*V[:2,1:])/J
    G=np.stack((hderiv(V,h,0),d,hderiv(V,h,2)),axis=1)
    G[1,2]+=EPS*V[2]
    G[2,2]-=EPS*V[1]
    G[:,2]/=J
    return V,G

def test_fast(e,T):
    h=e.h
    J=e.J
    g=e.g
    B=T[:,1].copy()
    A=-hderiv(T[:,0],h,0)*J-hderiv(T[:,2],h,2)
    A[:2,1:]+=EPS*B[:2,1:]
    A[1]-=EPS*T[2,2]
    A[2]+=EPS*T[1,2]
    A[:2,1:]/=J
    B[2]*=J
    B[0,0]*=J
    out=np.zeros(e.dims)
    for i,parts in enumerate(h.texture):
        for s,k,m,n,t in parts:
            idx=h.coord(m,n)
            out[k]+=t[:,None]*((A[i,idx]*g.w)@g.B[s]+(B[i,idx]*g.w)@g.D[s])
    return e.restrict(out)

class Transform:
    """Real cosine/sine amplitudes in the half-axial shift reflection class."""
    def __init__(self,h):
        self.h=h
        self.qx=h.Qx
        self.qz=h.Qz
        self.c=h.c
        self.info=[]
        for r in (0,1):
            a,b=np.meshgrid(np.arange(h.M+1),np.arange(h.N+1),indexing='ij')
            keep=(b>0)|((a+r)%2==0)
            x,z=a[keep],b[keep]
            odd=(x+r)%2
            loc=h.coord(x,z*(1-2*odd))
            sloc=h.coord(-x,z*(1-2*odd))
            mu=np.sqrt((1+(x!=0))*(1+(z!=0)))
            self.info.append((x,z,loc,sloc,x>0,np.where(odd,-1j,1.)/mu))
        self.modes=np.array([0,0,1])
        self.u,self.v=np.triu_indices(3)
        self.tensor=(self.u==2)^(self.v==2)
        self.tensor=self.tensor.astype(int)

    def forward(self,V):
        h=self.h
        ny=V.shape[-1]
        q=np.zeros((3,ny,self.qx,self.qz//2+1),complex)
        for i in range(3):
            x,z,a,b,l,p=self.info[self.modes[i]]
            c=V[i,a]
            w=V[i,b]*1j
            w[~l]=0
            q[i,:,x,z]=(c-w)*p[:,None]
            q[i,:,-x[l],z[l]]=(c[l]+w[l])*p[l,None]
        return fft.irfft2(q,s=(self.qx,self.qz),axes=(-2,-1),norm='forward',workers=1,
                          overwrite_x=True)

    def reverse(self,V):
        h=self.h
        ny=V.shape[1]
        q=fft.rfft2(V,s=(self.qx,self.qz),axes=(-2,-1),norm='forward',workers=1,
                    overwrite_x=True)
        out=np.zeros((6,h.c,ny))
        for i in range(6):
            x,z,a,b,l,p=self.info[self.tensor[i]]
            v=q[i,:,x,z]/p[:,None]
            out[i,a]=v.real
            out[i,b[l]]=-v[l].imag
        return out

    def tensor_terms(self,V,W=None):
        y=self.forward(V)
        if W is None:
            z=y[self.u]*y[self.v]
        else:
            z=y[self.u]*W[self.v]+W[self.u]*y[self.v]
        return self.reverse(z)

def transforms(h):
    if not hasattr(h,'transforms'):h.transforms=Transform(h)
    return h.transforms

def direct_product(V,h,W=None):
    Y=V.shape[-1]
    def forward(z):
        c=z.transpose(0,2,1).reshape(3,Y,h.nx,h.nz)
        return (h.X.T@c)@h.Z
    a,b=np.triu_indices(3)
    v=forward(V)
    F=v[a]*v[b] if W is None else v[a]*W[b]+W[a]*v[b]
    F=(h.X@F)@h.Z.T
    return F.reshape(6,Y,-1).transpose(0,2,1)/(h.Qx*h.Qz)

def element_force(e,x,S,weighted=True,fast=True,base=None,speed=0.):
    h=e.h
    V,T=kinematics_fast(e,x,weighted=weighted)
    mean=V[0,0].copy()
    if base is None:
        U=mean+e.speed+S*e.y*(1.-EPS*.5*e.y)
        W=None
    else:
        U,H,W=base
        T[0]-=(mean+speed)*H
        T[:,0]-=(mean+speed)*H
    V[0,0]=0
    T[0]-=U*V
    T[:,0]-=U*V
    t=transforms(h)
    B=t.tensor_terms(V,W) if fast else direct_product(V,h,W)
    for r,(i,j) in enumerate(zip(t.u,t.v)):
        T[i,j]-=B[r]
        if i!=j:T[j,i]-=B[r]
    v=test_fast(e,T)
    if e.phase is not None:
        v[e.phase]+=e.beta*x[e.phase]
    return v

def force(p,x,S,weighted=True,fast=True):
    z=np.zeros(p.size)
    for sl,e in p.elements:
        z[sl]+=element_force(e,x[sl],S,weighted,fast)
    return z

def base_field(e,x,S,weighted=True,fast=True):
    h=e.h
    V,_=kinematics_fast(e,x,weighted=weighted)
    U=V[0,0].copy()+e.speed+S*e.y*(1.-EPS*.5*e.y)
    V[0,0]=0.
    if fast:
        W=transforms(h).forward(V)
    else:
        c=V.transpose(0,2,1).reshape(3,len(e.y),h.nx,h.nz)
        W=(h.X.T@c)@h.Z
    return U,V,W

class Action:
    def __init__(self,p,x,S,weighted=True,fast=True):
        self.p=p
        self.S=S
        self.weighted=weighted
        self.fast=fast
        self.bases=[base_field(e,x[sl],S,weighted,fast) for sl,e in p.elements]

    def apply(self,u,s=0.):
        z=np.zeros(self.p.size)
        for (sl,e),base in zip(self.p.elements,self.bases):
            z[sl]+=element_force(e,u[sl],self.S,self.weighted,self.fast,base,s)
        return z

def verify(path):
    p,x,S=read_annulus(path)
    rng=np.random.default_rng(7)
    v=rng.normal(size=p.size)
    v/=la.norm(v)
    for weighted in (False,True):
        y=to_trial(p,x) if weighted else x.copy()
        for fast in (False,True):
            f=force(p,y,S,weighted,fast)
            print('residual',weighted,fast,la.norm(f),flush=True)
            if not weighted:
                print('versus independent',la.norm(f-p.residual(x,S)),flush=True)
            J=Action(p,y,S,weighted,fast)
            h=1.e-4
            u=J.apply(v)
            w=(force(p,y+h*v,S,weighted,fast)-force(p,y-h*v,S,weighted,fast))/(2*h)
            print('tangent error',la.norm(u-w),la.norm(u),
                  'speed',la.norm(J.apply(v,1.)-u-speed_force(p,x)),flush=True)

if __name__=='__main__':verify(sys.argv[1])
