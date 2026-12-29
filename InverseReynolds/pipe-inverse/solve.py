"""Approximate adjoint solves. Always check against the full weak form."""
from fast import *
from scipy.sparse.linalg import gmres,LinearOperator
from observ import Block,observations,traces,load

def low_model(p,coarse):
    """Keep the same low angular subspace through every radial order."""
    def mesh(d):
        v=d.cuts.copy()
        v[:,:2]=np.minimum(v[:,:2],np.array(coarse))
        return Mesh(d.points,*v.T,p.a,p.b)
    q=Annulus(mesh(p.original),p.eps,p.beta,right_mesh=mesh(p.right_mesh))
    q.update(p.eps,p.speed)
    m=np.full(q.size,-1,int)
    for (sl,e),(t,f) in zip(p.elements,q.elements,strict=True):
        ids=map_ang(e.h,f.h)
        u=np.full(e.dims,-1,int)
        u.ravel()[e.which]=np.arange(sl.start,sl.stop)
        keep=u[ids].ravel()[f.which]
        assert np.all((m[t]==-1)|(m[t]==keep))
        m[t]=keep
    assert (m>=0).all() and np.unique(m).size==q.size
    return q,m

def condition_scale(p):
    z=np.zeros(p.size)
    for sl,e in p.elements:
        L=e.L+4
        c=e.h.c
        R=e.g
        w=R.w
        J=1.-EPS*e.mid
        # The trial wave number in angular coordinates includes 1/J.
        # This diagonal is a heuristic residual weight, never a proof.
        h=e.h
        k=h.p**2+(h.q/J)**2
        scale=np.where(h.m>0,1.,1.)
        k2=h.k2
        T=R.A[0].diagonal()+k[:,None]*R.A[1].diagonal()
        Q=R.A[2].diagonal()+(k+k2)[:,None]*R.A[3].diagonal()+(k*k2)[:,None]*R.A[4].diagonal()
        E=np.where(h.pol[:,None],Q,T)
        trans=(np.maximum(1.-EPS*e.mid,1.e-6)/(1+10*EPS))
        E*=max(J,1./J)*np.maximum(1.,trans)**(-2)
        z[sl]+=e.restrict(E)
    return np.sqrt(z)

class InverseFactor:
    """Approximate adjoint elimination for many Kolmogorov measurements."""
    def __init__(self,fac):
        self.forward=[]
        self.backward=[]
        for (sl,e),(lu,E,B) in zip(fac.d.elements,fac.data,strict=True):
            G,info=la.lapack.dgetri(*lu,overwrite_lu=True,lwork=128*e.free)
            assert info==0
            k=e.free
            s=slice(sl.start,sl.start+k)
            i=slice(sl.start+k,sl.stop)
            if e.nb:self.forward.append((s,i,E.T.copy(order="C")))
            self.backward.append((s,i,B.T.copy(order="C") if e.nb else None,G.T))
        if fac.top is not None:
            i=fac.d.elements[-1][1].nb
            self.backward.append((slice(-i,None),slice(None,0),None,
                la.lu_solve(fac.top,np.eye(i),trans=1,check_finite=False)))
        self.backward.reverse()

    def adjoint(self,b):
        y=b.copy()
        for s,i,E in self.forward:y[i]-=E@y[s]
        for s,i,B,G in self.backward:
            if B is not None:y[s]-=B@y[i]
            y[s]=G@y[s]
        return y


class Solver:
    def __init__(self,p,base,low=(3,4),verbose=False,shift=0.,inverse=True,**kw):
        t=monotonic()
        self.p=p
        self.S=condition_scale(p)
        p.guess_shift=shift
        p.guess_low=low
        self.action=Fast(p,base,**kw)
        self.high=RapidPencils(p,base,low,store=verbose)
        self.q,self.ids=low_model(p,low)
        assert np.array_equal(self.high.indices,np.sort(self.ids))
        self.factor=low_solve(self.q,base)
        if inverse:self.factor=InverseFactor(self.factor)
        self.op=LinearOperator((p.size,p.size),matvec=self.apply,dtype=float)
        self.times=np.zeros(4)
        if verbose:
            print("ready","low",self.q.size,"time",monotonic()-t,"mem",mem(),flush=True)

    def left(self,b):
        x=self.high.solvehigh(b)
        x[self.ids]=self.factor.adjoint(b[self.ids])
        return x

    def apply(self,z):
        x=z/self.S if z.ndim==1 else z/self.S[:,None]
        t=monotonic()
        v=self.action(x)
        s=monotonic()
        lo=self.high.applylow(x)
        q=monotonic()
        u=self.high.solvehigh(v)
        r=monotonic()
        u+=x
        u[self.ids]=self.factor.adjoint(v[self.ids]+lo[self.ids])
        self.times+=np.array([s-t,q-s,r-q,monotonic()-r])
        return u*self.S if z.ndim==1 else u*self.S[:,None]

    def solve(self,b,rtol=1.e-9,atol=1.e-9,restart=36,cycles=5,init=None,verbose=False):
        a=self.S*self.left(b)
        t=monotonic()
        self.times[:]=0.
        runs=[]
        def record(f):
            runs.append(f)
            if verbose and len(runs)%10==0:
                print(len(runs),"%.5g"%f,"%.3g"%(monotonic()-t),flush=True)
        z,self.info=gmres(self.op,a,rtol=rtol,atol=atol,restart=restart,maxiter=cycles,
                          callback=record,callback_type="pr_norm",x0=init)
        self.its=len(runs)
        self.history=runs
        self.time=monotonic()-t
        if verbose:
            print("done",self.info,self.its,"%.5g"%runs[-1],"norm",la.norm(z),"elapsed",self.time,
                  "N low H A",self.times.round(4),"mem",mem(),flush=True)
        return z/self.S


def getkeys(p):
    t={}
    for sl,e in p.elements:
        idx,g=np.divmod(e.which,e.L+4)
        ix=np.arange(sl.start,sl.stop,dtype=np.int32)
        m=e.h.m[idx]
        n=e.h.n[idx]
        pol=e.h.pol[idx]
        v=np.where(g<2,g,g-2)
        for k in range(e.h.c):
            pass
        t[e.l]=e,sl
    return t


def row_map(p):
    lmap={}
    for sl,e in p.elements:
        table=np.full(e.dims,-1,dtype=np.int32)
        table.ravel()[e.which]=np.arange(sl.start,sl.stop,dtype=np.int32)
        lmap[e.l]=e.h,table,e.L
    return lmap


def index(h,ids):
    output=[]
    for (tag,y,k) in ids:
        if y not in h:
            output.append(-1)
            continue
        a,b,L=h[y]
        i=a.resize.get(tag,-1)
        j=k if k<2 else k+2
        output.append(b[i,j] if i>=0 and j<L+4 else -1)
    return np.array(output)


def initial(p,kind,n=0):
    b=np.zeros(p.size)
    if kind=="speed":
        b[p.phase]=1.
        return b
    u=row_map(p)
    if kind=='trace':
        a=list(traces(max(n,1)))[n]
    else:
        a=next(o for o in observations(load()) if o.m==int(kind) and o.n==n)
    ids=index(u,a.keys)
    ok=ids>=0
    b[ids[ok]]=a.P[0,ok]
    return b


def speed_test(basename="dyadic5",M=10,N=13,L=8,H=64.,low=(3,4),verbose=True,
               kinds=(('speed',0),('trace',1),(0,1),(3,2)),tol=1.e-9,**kw):
    t=monotonic()
    base=Base(basename,H=H,verbose=True)
    p=trial(base.p,M,N,L,H,edge=N)
    usage(p)
    s=Solver(p,base,low,True,**kw)
    for k,n in kinds:
        b=initial(p,k,n)
        print(k,n,"rhs",la.norm(b),flush=True)
        v=s.solve(b,rtol=tol,atol=tol*max(la.norm(b),1.e-6),verbose=verbose)
        print("norm",np.sqrt(v@metric(p,v,-1)),"time",monotonic()-t,flush=True)
        if k=="speed":np.save("/private/tmp/c11-speed.npy",v)
    return s


if __name__=="__main__":
    speed_test()

