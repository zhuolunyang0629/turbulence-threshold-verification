"""Piecewise rational annular trial fields for the elevenfold pipe calculation.

Ordinary real angular functions (no sqrt(2)) and ordinary Legendre
coefficients. A Ray stores an object array of Python integer numerators
with one positive integer denominator. No finite matrix solve is trusted.
All dyadic traces represent the unweighted potential, shared across knots.
Except on the axis slab, nonconstant potentials have the form J³D or J⁴P.
"""
from radial import *
from fractions import Fraction as Q
from math import lcm,gcd
from dataclasses import dataclass
from large_r.localized.rational import basis as raw_basis,multiply,raw_texture,unit
from src.rig.energy import check

E=Q(3,22)
A0=Q(403,512)
B0=Q(3,2)
S0=210
ZERO=Q(0)

def rational_y(y):
    return 1/E if float(y)==AXIS else Q(float(y))

def normalized_weight(e):
    h=e.h
    nu=(1+(h.m!=0))*(1+(h.n!=0))
    c=np.sqrt(nu)/np.where(h.k>0,h.k,1.)
    scale=np.broadcast_to(c[:,None],e.dims).copy()
    scale[:,4:]*=np.sqrt(e.rad)
    return e.restrict(scale)

def raw_weight(p):
    s=np.empty(p.size)
    for sl,e in p.elements:
        s[sl]=normalized_weight(e)
    return s

def to_trial(p,x):
    """Numerically interpolate an ordinary FE vector in the weighted trial."""
    out=x.copy()
    for sl,e in p.elements:
        if e.r==AXIS:continue
        chi=np.where(e.h.pol,4.,3.)[:,None]
        chi[0]=0.
        f,d,d2=e.evaluate(x[sl],e.y)
        J=e.J
        J0=1.-EPS*e.mid
        top=np.where(e.h.pol[:,None],d2+2*EPS*chi*d/J+EPS**2*chi*(chi+1)*f/J**2,
                     d+EPS*chi*f/J)*(J0/J)**chi
        c=e.local(x[sl])
        c[:,4:]=np.where(e.h.pol[:,None],top@e.g.project[1].T,top@e.g.project[0].T)
        out[sl]=e.restrict(c)
    return out

def pack_ints(a,n):
    a=np.asarray(a,dtype=object)
    v=np.empty(a.shape+(n,),dtype='<u8')
    for j in range(n):v[...,j]=(a>>(64*j))%(1<<64)
    check(np.all((a>>(64*n-1))==(0-(a<0))),'signed coefficient overflow')
    return v

def unpacked(v):
    check(v.dtype==np.dtype('<u8') and 1<=v.shape[-1]<=7,'packed format')
    a=v[...,-1].view('<i8').astype(object)
    for j in reversed(range(v.shape[-1]-1)):a=(a<<64)+v[...,j].astype(object)
    return a

def nearest(x,bits):
    return np.frompyfunc(int,1,1)(np.rint(np.ldexp(x,bits)))

def save_dyadic(p,c,s,bits,path):
    n=(bits+63+24)//64
    np.savez_compressed(path,raw=pack_ints(c,n),bits=bits,s=str(s),
        cuts=p.original.cuts,points=p.original.points,
        right_cuts=p.right_mesh.cuts,right_points=p.right_mesh.points)

def propose(p,x,path,bits=132,weighted=False):
    z=x if weighted else to_trial(p,x)
    c=nearest(z*raw_weight(p),bits)
    s=int(np.rint(np.ldexp(p.speed,bits)))
    save_dyadic(p,c,s,bits,path)
    return c,s

def read_dyadic(path,lean=False):
    with np.load(path,allow_pickle=False) as f:
        bits=int(f['bits'])
        check(60<=bits<=320,'trial precision')
        s=int(str(f['s']))
        c=unpacked(f['raw'])
        def get(side):
            v=f[side+'points']
            cut=f[side+'cuts']
            check(v.ndim==1 and v[0]==0 and 2<=len(v)<=400 and v.dtype==np.float64,
                  'radial points')
            check(np.all(np.isfinite(v)) and np.all(np.diff(v)>0) and v[-1]<=2.**24,'radial range')
            check(cut.shape==(len(v)-1,3) and cut.dtype.kind=='i' and
                  np.all(cut>=0) and np.all(cut<=[96,120,80]) and
                  np.all(cut[:,2]>=1) and np.all(np.diff(cut[:,:2],axis=0)<=0),
                  'Fourier and Legendre cuts')
            return layout(v,cut,lean=lean)
        d=get('')
        r=get('right_')
    check(r.H==AXIS and r.cuts[-1,1]==0,'axis element')
    check(d.M==r.M and d.N==r.N,'shared central modes')
    p=Annulus(d,EPS,right_mesh=r)
    check(c.shape==(p.size,) and np.max(abs(c))<1<<(bits+23),'trial values')
    check(abs(s)<1<<(bits+15),'speed')
    p.update(EPS,float(Q(s,1<<bits)))
    return p,c,s,bits

def floating(p,c,s,bits):
    p.update(EPS,float(Q(s,1<<bits)))
    return np.ldexp(np.asarray(c,float),-bits)/raw_weight(p)

@dataclass
class Ray:
    num: np.ndarray
    den: int

    def __post_init__(self):
        check(type(self.den)==int and self.den>0 and self.num.dtype==object,'rational array')

    def __getitem__(self,j):return Ray(self.num[j],self.den)

    def times(self,q):
        q=Q(q)
        return Ray(self.num*q.numerator,self.den*q.denominator)

    def __add__(self,b):
        d=lcm(self.den,b.den)
        return Ray(self.num*(d//self.den)+b.num*(d//b.den),d)

    def __sub__(self,b):
        return self+b.times(-1)

    def decimal(self):
        if self.den.bit_length()<=940 and np.max(abs(self.num))<(1<<1018):
            return np.asarray(self.num,float)/float(self.den)
        return np.frompyfunc(lambda v:float(Q(v,self.den)),1,1)(self.num).astype(float)

    def transform(self,T):
        a,d=T
        n=self.num.shape
        u=multiply(self.num.reshape(-1,n[-1]),a)
        return Ray(u.reshape(n[:-1]+(a.shape[1],)),self.den*d)

    def pad(self,n):
        k=self.num.shape[-1]
        if k==n:return self
        if n<k:
            check(not np.any(self.num[...,n:]),'nonzero dropped modes')
            return self[...,:n]
        v=np.zeros(self.num.shape[:-1]+(n,),dtype=object)
        v[...,:k]=self.num
        return Ray(v,self.den)

def common(*rays):
    d=lcm(*(a.den for a in rays))
    return [a.num*(d//a.den) if d!=a.den else a.num for a in rays],d

def integral_table(T):
    d=lcm(*(Q(v).denominator for v in T.flat))
    w=np.frompyfunc(lambda a:int(Q(a)*d),1,1)(T)
    return w,d

@lru_cache(512)
def weighted_shapes(l,r,L,kind):
    """Integer transform from the raw potental coefficients to D,P or mean."""
    basis,den=raw_basis(1.,L)
    pol=kind in (2,4)
    base=basis[int(pol)]
    q=kind if kind>=3 else 0
    rad=(r-l)/2
    M=base.astype(object).copy()
    for j in range(L+4):
        b=rad if pol and j not in (0,2) else Q(1)
        M[j]*=b/den
    if q:
        for u,y in ((0,l),(2,r)):
            J=1-E*y
            if pol:M[u]+=M[u+1]*(q*E/J)
            M[u]*=1/J**q
            M[u+1]*=1/J**q
        M[4:]*=1/(1-E*(l+r)/2)**q
    return integral_table(M)

@lru_cache(512)
def linear_table(k,j0,j1):
    v=np.zeros((k,k+1),dtype=object)
    for n in range(k):
        v[n,n]=j0
        if n:v[n,n-1]=j1*Q(n,2*n+1)
        v[n,n+1]=j1*Q(n+1,2*n+1)
    return integral_table(v)

@lru_cache(128)
def derivative_table(k,r):
    m=np.zeros((k,k),dtype=object)
    for j in range(k):
        for n in range(j-1,-1,-2):m[j,n]=Q(2*n+1)/r
    return integral_table(m)

def dY(c,rad):
    return c.transform(derivative_table(c.num.shape[-1],rad))

def jtimes(c,l,r):
    return c.transform(linear_table(c.num.shape[-1],1-E*(l+r)/2,-E*(r-l)/2))

def jdivide(c,l,r):
    """Polynomial division by J with an exact zero remainder check."""
    m,den=linear_table(c.num.shape[-1]-1,1-E*(l+r)/2,-E*(r-l)/2)
    y=c.num.copy()*den
    u=np.zeros(y.shape[:-1]+(m.shape[0],),dtype=object)
    for j in reversed(range(m.shape[0])):
        u[...,j]=y[...,j+1]*Q(1,m[j,j+1])
        y[...,j+1]=0
        y[...,j]-=u[...,j]*m[j,j]
        if j:y[...,j-1]-=u[...,j]*m[j,j-1]
    check(not np.any(y),'axis divisibility')
    b,d=integral_table(u)
    return Ray(b,c.den*d)

def angular_derivative(c,h,j):
    ids=np.arange(h.c).reshape(h.nx,h.nz)
    m=signed_index(np.arange(h.nx))
    n=signed_index(np.arange(h.nz))
    if j==0:
        k=ids[packed(-m)].ravel()
        v=np.repeat(m,h.nz).astype(object)
        scale=A0
    else:
        k=ids[:,packed(-n)].ravel()
        v=np.tile(n,h.nx).astype(object)
        scale=B0
    return Ray(c.num[...,k,:]*v[:,None],c.den).times(scale)

def rotate(c):
    z=c.num[[0,2,1]].copy()
    z[0]=0
    z[2]*=-1
    return Ray(z,c.den)

def raystack(seq,axis=0):
    v,d=common(*seq)
    return Ray(np.stack(v,axis=axis),d)

def assemble(h,d,psi,tp):
    arrays,n=common(d,psi,tp)
    z=np.zeros((3,h.c,d.num.shape[-1]),dtype=object)
    for i,parts in enumerate(raw_texture(h)):
        for s,idx,m,k,w in parts:
            choose=idx!=0
            z[i,h.coord(m[choose],k[choose])]+=arrays[s][idx[choose]]*w[choose,None]
    return Ray(z,n*unit(h)**2)

class Slab:
    """Exact polynomial arrays for one interval.

    .V includes the mean correction and excludes the prescribed base.
    .G is its gradient in the orthonormal moving cylindrical frame.
    .U includes base, speed shift and mean correction (no waves).
    .W is the fluctuation divided by J on bulk elements, .D its gradient
    before division, then divided by J. Both are None in the axis element.
    """
    def __init__(self,e,coeff,s,bits,base=True,minimal=False):
        self.e=e
        self.h=h=e.h
        self.l=l=rational_y(e.l)
        self.r=r=rational_y(e.r)
        self.rad=rad=(r-l)/2
        self.mid=mid=(r+l)/2
        self.axis=r==1/E
        check(l<r<=1/E and e.eps==EPS and h.a==A and h.b==B,'slab geometry')
        if self.axis:check(h.N==0,'angular modes at axis')
        n=e.L+4
        u=np.zeros(e.dims,dtype=object)
        u.ravel()[e.which]=coeff
        check(not np.any(u[~h.pol][:,[1,3]]),'spurious slope data')
        self.trace=np.stack((u[:,:2],u[:,2:4]))
        def apply(mask,kind):
            T=weighted_shapes(l,r,e.L,kind)
            v=np.zeros(e.dims,dtype=object)
            v[mask]=multiply(u[mask],T[0])
            return Ray(v,(1<<bits)*T[1])
        self.mean=mean=apply(np.arange(h.c)==0,0)[0]
        self.dmean=dY(mean,rad)
        extra=np.zeros(n,dtype=object)
        ycoef=[Q(s,1<<bits),ZERO,ZERO]
        if base:
            ycoef[0]+=S0*(mid-E*(mid**2+rad**2/3)/2)
            ycoef[1]=S0*rad*(1-E*mid)
            ycoef[2]=-S0*E*rad**2/3
        extra[:3]=ycoef
        self.U=mean+Ray(*integral_table(extra))
        d=apply((~h.pol)&(np.arange(h.c)!=0),0 if self.axis else 3)
        psi=apply(h.pol,2 if self.axis else 4)
        if self.axis:
            f=assemble(h,d,psi,dY(psi,rad))
            a=jdivide(f[:2],l,r).pad(n)
            V=raystack((a[0],a[1],f[2]))
            Z=jdivide(rotate(V).times(E),l,r).pad(n)
            G=raystack((angular_derivative(V,h,0),dY(V,rad),Z),axis=1)
            self.W=self.D=None
        else:
            T=lambda c:jtimes(c,l,r)
            tp=T(dY(psi,rad))-psi.pad(n+1).times(4*E)
            z=assemble(h,d.pad(n+1),T(psi),tp)
            z3=T(z[2])
            Z=raystack((z[0].pad(n+2),z[1].pad(n+2),z3))
            W=T(Z)
            D=raystack((angular_derivative(W,h,0),T(dY(Z,rad))-Z.pad(n+3).times(2*E),
                        (angular_derivative(Z,h,2)+rotate(Z).times(E)).pad(n+3)),axis=1)
            self.W=W
            self.D=D
            if minimal:
                check(not np.any(D.num[0,0]+D.num[1,1]+D.num[2,2]),
                      'cylindrical divergence')
                self.speed=Q(s,1<<bits)
                return
            V=T(W)
            G=T(D)
        k=V.num.shape[-1]
        z,den=common(V,mean.pad(k))
        z[0][0,0]=z[1]
        self.V=Ray(z[0],den)
        z,den=common(G,self.dmean.pad(k))
        z[0][0,1,0]=z[1]
        self.G=Ray(z[0],den)
        check(not np.any(self.G.num[0,0]+self.G.num[1,1]+self.G.num[2,2]),
              'cylindrical divergence')
        self.speed=Q(s,1<<bits)

def slabs(p,c,s,bits,base=True):
    for sl,e in p.elements:
        yield Slab(e,c[sl],s,bits,base=base)

def endpoint(v,which):
    if which<0:
        sign=(-1)**np.arange(v.num.shape[-1])
        return Ray((v.num*sign.astype(object)).sum(axis=-1),v.den)
    return Ray(v.num.sum(axis=-1),v.den)

def continuity(p,c,s,bits,base=True):
    old=None
    h=p.angles
    from large_r.localized.mesh import common as idx_map
    for f in slabs(p,c,s,bits,base=base):
        idx=idx_map(h,f.h)
        z=np.zeros((2,h.c,2),dtype=object)
        z[:,idx]=f.trace
        if old is not None:
            check(np.array_equal(z[0],old),'interface mismatch')
        else:
            check(not np.any(z[0,1:]),'outer boundary')
        old=z[1]
        if not f.l:
            check(z[0,0,0]==0,'pinned mean')
    check(not np.any(old[1:]),'axis clamping')

def compare(p,x,c,s,bits):
    from numpy.polynomial.legendre import legvander
    err=[]
    for (sl,e),q in zip(p.elements,slabs(p,c,s,bits)):
        V,G=kinematics(e,x[sl],p.eps)
        L=legvander(e.g.x,q.V.num.shape[-1]-1).T
        nu=np.sqrt((1+(e.h.m!=0))*(1+(e.h.n!=0)))[:,None]
        e1=la.norm(V-(q.V.decimal()@L)/nu)
        e2=la.norm(G-(q.G.decimal()@L)/nu)
        err.append([e1,e2])
    return np.array(err)

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('input')
    arg.add_argument('--out')
    arg.add_argument('--bits',type=int,default=132)
    k=arg.parse_args()
    if k.out:
        p,x,S=read_annulus(k.input)
        propose(p,x,k.out,bits=k.bits)
        p,c,s,bits=read_dyadic(k.out)
        err=compare(p,x,c,s,bits)
        print('weighted interpolation discrepancy',err.max(axis=0),err.argmax(axis=0))
    else:
        p,c,s,bits=read_dyadic(k.input)
    continuity(p,c,s,bits)
    print('verified layout, interfaces and divergence',p.size,len(p.elements),p.speed,
          c[p.phase],flush=True)

if __name__=='__main__':main()
