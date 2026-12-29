"""C++ acceleration of the proposal search. This is not a verifier."""
from discrete import *
import subprocess, ctypes as ct, tempfile
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

I,D,V=ct.c_int,ct.c_double,ct.c_void_p
class Parameters(ct.Structure):
    _fields_=[(i,I) for i in ['M','N','L','Q','X','Z']]+[(d,D) for d in ['a','b','eps']]+[
        (name,V) for name in ('loc','R','B','Xf','Xb','Zf','Zb','H','weights','base','shift')]+[
        ('loM',I),('loN',I)]


def angular(m,n,X,Z):
    ix=np.r_[0,np.repeat(np.arange(1,m+1),2)]
    order=np.argsort(ix%2,kind="stable")
    Xf=trig(m,X).T[:,order]
    z=np.arange(Z)+.5
    k=np.arange(n+1)
    w=np.cos(np.pi*k[:,None]*z/Z)
    v=np.sin(np.pi*k[:,None]*z/Z)
    if n==0:
        v[:]=0.
    W=np.stack((w,v))
    W[:,1:]*=np.sqrt(2.)
    return Xf,W


def evaluate(base,e,Qx,Qz,g=None):
    if g is None:g=e.g
    h,C,U=base.vals(e,g)
    # half-grid in Z
    z=np.arange(Qz)+.5
    Z=np.zeros((h.nz,Qz))
    Z[0]=1.
    t=np.pi*np.arange(1,h.N+1)[:,None]*z/Qz
    Z[1::2]=np.sqrt(2.)*np.cos(t)
    Z[2::2]=np.sqrt(2.)*np.sin(t)
    Y=C.transpose(0,2,1).reshape(3,len(g.x),h.nx,h.nz)
    field=trig(h.M,Qx).T@Y@Z
    return np.ascontiguousarray(field.transpose(0,2,1,3))


def config(base,p,ex=5,ez=6,order=None):
    for sl,e in p.elements:
        h=e.h
        if order:
            g=rule(e.rad,e.L,e.L+order)
        else:
            g=e.g
        M,N,L,Q=h.M,h.N,e.L+4,len(g.x)
        ha=base.data[e.l,e.r][0]
        if not (M or ha.M or N or ha.N):
            continue
        X=2*M+1+min(ha.M,ex)
        Z=N+1+min((ha.N+1)//2,ez)
        z=angular(M,N,X,Z)
        Xf,Zf=z
        Xf/=np.sqrt(X)
        Zf/=np.sqrt(Z)
        C=e.h.c
        R=np.concatenate([g.B[0],g.D[0],g.B[1],g.B[2],g.D[2]]).T
        W=np.concatenate(g.B)
        loc=np.full(e.dims,-1,dtype=np.int32)
        loc.ravel()[e.which]=np.arange(sl.start,sl.stop,dtype=np.int32)
        J=1.-EPS*(e.mid+e.rad*g.x)
        U=evaluate(base,e,X,Z,g)
        arrays=(loc,R,W,Xf,Xf.T,Zf,Zf.transpose(0,2,1),J,g.w,U)
        arrays=[np.ascontiguousarray(u) for u in arrays]
        shift=getattr(p,'guess_shift',0.)
        vals=shift*np.exp(-.6*(e.mid+e.rad*g.x)**2) if shift else None
        yield Parameters(M,N,L,Q,X,Z,A,B,EPS,*(a.ctypes.data for a in arrays),
              vals.ctypes.data if shift else None,*getattr(p,'guess_low',(0,0))),arrays+[vals]


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory(prefix="pipe-fast-") as tmp:
        target=Path(tmp)/"fast.so"
        opts=["-dynamiclib","-framework","Accelerate"] if sys.platform=="darwin" else ["-shared","-lblas"]
        subprocess.run(["c++","-std=c++17","-O3","-ffast-math","-fPIC",str(Path(__file__).with_name("fast.cpp")),*opts,"-o",str(target)],check=True)
        lib=ct.CDLL(str(target))
    lib.angle_action.argtypes=[I,ct.POINTER(Parameters),V,V,I,I,I]
    lib.angle_action.restype=I
    return lib


class Fast:
    def __init__(self,p,base,workers=1,**kw):
        self.p=p
        self.lib=native()
        conf,self.references=zip(*config(base,p,**kw))
        self.config=(Parameters*len(conf))(*conf)
        self.workers=workers
        self.threads=ThreadPoolExecutor(workers) if workers>1 else None
    def __call__(self,x):
        work=min(self.workers,x.shape[1] if x.ndim==2 else 1)
        z=np.ascontiguousarray(x.reshape(self.p.size,-1))
        assert z.dtype==np.float64 and z.shape[1]<256
        y=np.zeros_like(z)
        args=(len(self.config),self.config,z.ctypes.data,y.ctypes.data,z.shape[1])
        if work==1:
            self.lib.angle_action(*args,0,1)
        else:
            fut=[self.threads.submit(self.lib.angle_action,*args,j,work) for j in range(work)]
            for f in fut:f.result()
        return y.reshape(x.shape)


def slow(p,base,z):
    y=np.zeros_like(z)
    for sl,e in p.elements:
        V,G=kinematics(e,z[sl],p.eps)
        T=G+G.swapaxes(0,1)
        h=e.h
        h0=base.data[e.l,e.r][0]
        X=2*h.M+h0.M+1
        Z=h.N+1+(h0.N+1)//2
        W=evaluate(base,e,X,Z)
        u=trig(h.M,X)
        k=np.arange(1,h.N+1)
        v=np.ones((h.nz,Z))
        t=np.pi*k[:,None]*(np.arange(Z)+.5)/Z
        v[1::2]=np.sqrt(2.)*np.cos(t)
        v[2::2]=np.sqrt(2.)*np.sin(t)
        H=T.transpose(0,1,3,2).reshape(3,3,len(e.y),h.nx,h.nz)
        F=-np.einsum('ijtax,jatx->itax',u.T@H@v,W)
        kw=(u@F@v.T).reshape(3,len(e.y),h.c).transpose(0,2,1)/(X*Z)
        kw[2]*=e.J
        kw[0,0]*=e.J
        R=np.zeros(e.dims)
        for i,parts in enumerate(h.texture):
            for s,l,m,n,f in parts:
                R[l]+=f[:,None]*((kw[i,h.coord(m,n)]*e.g.w)@e.g.B[s])
        y[sl]+=e.restrict(R)
    return y


def benchmark(M=8,N=10,L=7,path="dyadic5",check=True):
    base=Base(path,H=64.,verbose=True)
    p=trial(base.p,M=M,N=N,L=L,edge=N,H=64.)
    usage(p)
    start=monotonic()
    action=Fast(p,base,workers=2,ex=50 if check else 6,ez=50 if check else 5)
    z=np.random.default_rng(20261222).normal(size=(p.size,4))
    t=monotonic()
    print("config",t-start,"mem",mem(),flush=True)
    f=action(z)
    print("action",monotonic()-t,flush=True)
    if check:
        g=slow(p,base,z[:,0])
        print("relative err",la.norm(f[:,0]-g)/la.norm(g))
        for sl,e in p.elements:
            err=la.norm(f[sl,0]-g[sl])
            if err>1.e-7:
                print(e.l,err)
                break
    for a in [z[:,0],z]:
        t=monotonic()
        for _ in range(3): f=action(a)
        print("per RHS",a.shape,(monotonic()-t)/(3*(a.size/p.size)),"mem",mem(),flush=True)

if __name__=="__main__":
    benchmark()


class Pencil(ct.Structure):
    _fields_=[(i,I) for i in ['count','n','r']]+[(d,V) for d in ['I','F','R','B']]

class RapidPencils(Pencils):
    def __init__(self,p,base,low,store=True):
        super().__init__(p,base,low,store)
        self.lib=native()
        self.lib.precondition.argtypes=[ct.POINTER(Pencil),I,V,V,I,I]
        self.lib.precondition.restype=I
        self.refs=[]
        def one(ids,f,r=None,b=None):
            m,n,t=f.shape
            assert n==t and ids.shape[1]<=200 and f.dtype==np.complex128
            assert ids.dtype==np.int32 and ids.shape[0]==m
            inputs=[np.ascontiguousarray(v) if v is not None else None for v in (ids,f,r,b)]
            self.refs.append(inputs)
            return Pencil(m,n,ids.shape[1]-n,*(v.ctypes.data if v is not None else None for v in inputs))
        self.small=(Pencil*len(self.D))(*(one(*u) for u in self.D))
        self.large=(Pencil*len(self.data))(*(one(*u) for u in self.data))

    def applylow(self,z):
        x=np.ascontiguousarray(z,dtype=float)
        assert x.shape[0]==self.p.size and 0<x.size//self.p.size<256
        y=np.zeros_like(x)
        self.lib.precondition(self.small,len(self.small),x.ctypes.data,y.ctypes.data,
                              x.size//self.p.size,0)
        y[self.p.phase]+=self.p.beta*z[self.p.phase]
        return y

    def solvehigh(self,b):
        x=np.array(b,dtype=float,order='C',copy=True)
        assert x.shape[0]==self.p.size and 0<x.size//self.p.size<256
        self.lib.precondition(self.large,len(self.large),x.ctypes.data,x.ctypes.data,
                              x.size//self.p.size,1)
        return x

def pencil_check(p,base,low=(3,4)):
    P=RapidPencils(p,base,low)
    rng=np.random.default_rng(20261222)
    for n in (1,4,8):
        x=rng.normal(size=(p.size,n))
        y=P.applylow(x)
        z=Pencils.applylow(P,x)
        v=P.solvehigh(x)
        u=Pencils.solvehigh(P,x)
        print(n,"low",la.norm(y-z)/la.norm(z),"high",la.norm(v-u)/la.norm(u),flush=True)
        t=monotonic()
        for i in range(4): r=P.applylow(x)
        a=monotonic()
        for i in range(4): r=P.solvehigh(x)
        b=monotonic()
        print("per RHS",n,"low %.4g"%((a-t)/n/4),"high %.4g"%((b-a)/n/4),flush=True)

