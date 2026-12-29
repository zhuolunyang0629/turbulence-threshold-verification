"""Check full adjoint column residuals as described in adjoint.md."""
from dual_tables import *
from src.rig.planes import Planes
from large_r.localized.adjoint import magnitude
from large_r.localized.mesh import common as matching
from math import sqrt


@lru_cache(120)
def bigger(M,N):
    return Angles(int(M),int(N),A,B)

def robust(X):
    check(X.size<=10**8,'sum of norms')
    return float(np.sqrt(np.sum(X*X)+1.e-280)*(1+16*U*X.size)+1.e-200)

def radial_norms(X):
    check(X.size<=10**8,'radial norm size')
    return np.sqrt(np.sum(X*X,axis=(1,2))+1.e-280)*(1+16*U*X.size)+1.e-200

def gap(a,b):
    # All nonzero gaps are safely in the normal range. Check against
    # squared values as well so no separate libm hypot assumption is needed.
    d=np.hypot(a,b)
    s=a*a+b*b
    check(np.all(np.isfinite(d)) and np.all(abs(d*d-s)<=16*U*s),'gap arithmetic')
    return d


def piola(h,y):
    # Pointwise (joint) trial estimate. Integral from the outer wall,
    # except the horizontal mean which is pinned at zero.
    J=1.-EPS*y
    if J<=1.e-10:
        check(y==prof.AXIS,'axis label')
        return np.zeros(h.c)
    check(J>=1.e-4,'joint height')
    W=max(1.,J/(1+10*EPS))
    d=gap(h.p*J,np.maximum(0.,h.q-EPS))
    d[0]=1.
    d[(h.m%2!=0)&(h.n==0)]=gap(h.p[(h.m%2!=0)&(h.n==0)]*J,EPS)
    m0=(h.m==0)&(h.n>0)
    d[m0&~h.pol]=h.q[m0&~h.pol]
    numer=np.full(h.c,max(1.,J*J))
    numer[(m0&~h.pol)|((h.n==0)&h.pol)]=J*J
    numer[(h.m%2!=0)&(h.n==0)]=1.
    w2=W*W
    w4=w2*w2
    out=numer/d / np.where(h.m==0,np.where(h.pol,w4*w4,w2),w4)
    out[0]=min(abs(y),2./EPS) if y<0 else y/J
    return out


def interior(h,l,r):
    a=1.-EPS*r
    b=1.-EPS*l
    check(a>=1.e-4 and b<1.e7,'ordinary radial interval')
    d=gap(h.p*a,np.maximum(0.,h.q-EPS))
    d[0]=1.
    W=max(1.,a/(1+10*EPS))
    m0=(h.m==0)&(h.n>0)
    d[m0&~h.pol]=h.q[m0&~h.pol]
    ratio=EPS/d
    f=b*(1+ratio*ratio)
    numer=np.maximum(1./a,f)
    mask=(m0&~h.pol)|((h.n==0)&h.pol)
    numer[mask]=f[mask]
    numer[(h.m%2!=0)&(h.n==0)]=1./a
    w2=W*W
    w4=w2*w2
    out=numer/np.where(h.m==0,np.where(h.pol,w4*w4,w2),w4)
    out[0]=1./(a*w2)
    return out


def rulebook(h):
    p=np.abs(h.m)
    n=h.n
    return (p*(h.N+1)+n).astype(np.int32)


class Transform:
    """Sum radial table actions followed by weighted partial permutations."""
    def __init__(self,maps,data,full):
        self.full=full
        self.actions=[]
        for key,parts in maps.items():
            B=data[key]
            T=np.ascontiguousarray(B.x)
            # Absolute bound per source input, preserving powers of frequency.
            err=matrix_error(B)
            check(len(parts)<200,'angular terms')
            self.actions.append((T,err,parts))
        self.terms=sum(len(parts) for t,e,parts in self.actions)
        check(self.terms<100,'number of angular terms')

    def apply(self,native,shape,u,norms,out=None):
        if out is None:out=np.zeros(shape)
        error=0.
        for T,e,parts in self.actions:
            ix=np.concatenate([a for a,_,_ in parts])
            if len(ix)<.35*u.shape[0]:
                ids,back=np.unique(ix,return_inverse=True)
                v=native(T,u[ids])
                start=0
            else:
                ids=None
                v=native(T,u)
            for a,b,w in parts:
                # The exact phase map of a term is a signed scaled partial
                # permutation. Account for 200 scalar roundings including the
                # angular multipliers and all additions in this transform.
                if ids is not None:
                    q=back[start:start+len(a)]
                    start+=len(a)
                else:q=a
                value=w[:,None,None]*v[q]
                out[b]+=value
                error+=e*robust(w*norms[a])+256*U*robust(value)
        return out,error


class Panel:
    """One exact physical profile slab, and the proposed dual test space on it."""
    def __init__(self,e,f,L):
        self.e=e
        check(e.l==float(f.l) and e.r==float(f.r) and e.eps==EPS,'interval mismatch')
        self.axis=f.axis
        self.l,self.r=e.l,e.r
        self.L=L
        h=e.h
        check(h.a==A and h.b==B and not (h.plain or h.anti),'test angles')
        g=self.h=bigger(h.M+f.h.M,h.N+f.h.N)
        check(not self.axis or not g.N,'axis angular support')
        K=self.K=coefficients(f,L)
        X=4*(g.M//2+1)
        Z=g.N+1
        self.anti=False
        self.left=horizontal(h.M,h.N,X,Z)
        self.right=horizontal(g.M,g.N,X,Z)
        values,jnode,dw=radial_quadrature(f,L,K)
        self.J=jnode.x
        self.jerr=float(np.max(jnode.r)+8*U*np.max(abs(self.J)))
        self.limitJ=max(1.,1.-EPS*f.l)
        self.base,self.err=base_grid(f,K,X,Z)
        self.limit=float(inflate(np.max(abs(self.base))+self.err,100))
        D,C,B0=groups(h,g,self.axis)
        self.strain=Transform(D,values,h)
        self.linear=Transform(C,values,g)
        self.flux=Transform(B0,values,g)
        self.back=[]
        for s,w,T,H,parts in wall_force(g,f,K,jnode,dw):
            self.back.append((np.ascontiguousarray(T.x),matrix_error(T),
                              np.ascontiguousarray(H.x[:4]),matrix_error(H[:4]),parts))
        self.ix=int(velocity_map(g,0,np.array([0]),np.array([0]))[0][0])
        self.leftw=piola(g,e.l)
        self.rightw=piola(g,e.r)
        if not self.axis:
            self.a=interior(g,e.l,e.r)
            self.rows=sqrt(.5*self.a.max()+self.leftw.max()+self.rightw.max())
            amin=min(A,(B-EPS)/self.limitJ)
            force=max(self.limitJ/np.sqrt(1.-EPS*e.r)/amin,
                      np.sqrt((e.r-e.l)*max(self.leftw[0],self.rightw[0])))
            self.axis_bound=0.
            self.force=float(force)
        else:
            check(e.l>=7. and e.l<=7.32,'axis treatment width')
            self.a=np.zeros(g.c)
            self.rows=sqrt(self.leftw.max())
            # E=3/22 and l>=7 imply J(l)<=1/22.
            # On the last interval int |log(J)|/E dY < 12.
            self.force=self.axis_bound=4.
            check(np.all((dw.x>0)&(dw.r<=24*U*dw.x)),'axis quadrature radii')
            self.axisw=dw.x
            # Only n=0 at the axis. Extract the constant axial force,
            # which is an exact endpoint functional, on even harmonics.
            m=np.arange(2,g.M+1,2)
            a=np.stack((m,-m),axis=1).ravel()
            self.axis_x,self.axis_s=velocity_map(g,0,a,a*0)
            self.axis_u=np.array([g.resize[w,0,True] for w in a],np.int32)
            self.axis_scale=(1.-EPS*e.l)/sqrt(4*EPS*A)
            self.swirl_scale=sqrt(1.-EPS*e.l)/EPS
            m=np.arange(1,g.M+1,2)
            a=np.stack((m,-m),axis=1).ravel()
            self.axis_z=velocity_map(g,2,a,a*0)[0]
        self.splits=rulebook(g)
        self.bubbles=K+4

    def project(self,native,volume,flux):
        k=volume.shape[-1]
        z=np.zeros((self.h.c,self.K+4,k))
        er=normsum=0.
        for T,e,H,f,parts in self.back:
            grad=np.zeros((self.h.c,2,k))
            v=None if self.axis else np.zeros((self.h.c,self.K,k))
            s=t=0.
            for a,b,w in parts:
                vol=w[:,None,None]
                wk=vol*flux[b]
                grad[a]+=wk
                t+=robust(wk)
                if v is not None:
                    q=vol*volume[b]
                    v[a]+=q
                    s+=robust(q)
            if v is not None:
                z+=native(T,v)
                er+=e*robust(v)+256*U*robust(T)*s
            z[:,:4]+=native(H,grad)
            er+=f*robust(grad)+256*U*robust(H)*t
        return z,er

    def apply(self,native,u,raw=False):
        h=self.e.h
        g=self.h
        n=u.shape[2]
        check(u.shape==(h.c,self.L+4,n) and u.dtype==np.float64 and
              u.size<=10**8 and np.max(np.abs(u))<=1.e8 and not np.any(u[~h.pol,1:4:2]),
              'potential batch')
        norms=radial_norms(u)
        W,ds=self.strain.apply(native,(12*(h.M+1)*(h.N+1),self.K,n),u,norms)
        value=robust(W)
        W=W.reshape(h.M+1,h.N+1,6,2,self.K,n).transpose(0,1,2,4,3,5)
        R=native.horizontal(self,W)
        R=R.transpose(0,1,2,4,3,5).reshape(-1,self.K,n)
        del W
        dx=max(self.left.error,self.right.error,getattr(self,'xerr',0.))
        check(dx<1.e-7,'angular table bound')
        grid=(3*self.err+4*self.limit*(5*dx+128*U))*value
        strain=3*self.limit*ds
        # The horizontal mean of the axial force multiplies a physical d.
        mean_err=self.jerr*robust(R[self.ix])+256*U*self.limitJ*robust(R)
        R[self.ix]*=self.J[:,None]
        U0,lin=self.linear.apply(native,R.shape,u,norms,out=R)
        Q,flux=self.flux.apply(native,(R.shape[0],2,n),u,norms)
        if raw:return U0,Q,value
        z,dz=self.project(native,U0,Q)
        axis_loss=0.
        if self.axis:
            ix=self.axis_x
            b=(U0[ix].transpose(0,2,1)@self.axisw)/(self.r-self.l)
            U0[ix]-=b[:,None,:]*self.axisw[None,:,None]
            v=b*self.axis_s[:,None]
            q=self.axis_u
            z[q[0::2],0]+=v[1::2]
            z[q[1::2],0]-=v[0::2]
            # Treat the computed b as an exact coefficient. Only the
            # subtract-and-add operations require an error allowance.
            dz+=64*U*(robust(v)+robust(z[q,0]))
            lin+=(64*U*robust(U0[ix])+128*U*robust(self.axisw)*robust(v))
            axis_loss=(self.axis_scale*robust(U0)+4.*robust(U0[self.ix])
                       +self.swirl_scale*robust(U0[self.axis_z]))
        loss=np.array([float(self.force*(self.limitJ*(grid+strain)+mean_err+lin)),
                       float(self.rows*(dz+self.limitJ*flux)), axis_loss])
        return z,float(self.limitJ)*((value+ds)*(value+ds)),loss


def interpolate(e,x,L,axis=False):
    """Propose weighted test amplitudes from a raw finite expansion.

    Joint traces are copied verbatim. Numerical quadrature here has no role
    in the residual proof, since the returned numbers define the test.
    """
    t=x.shape[1]
    h=e.h
    c=np.zeros((h.c,e.L+4,t))
    c.reshape(-1,t)[e.which]=x
    if axis:
        check(L==e.L and h.N==0 and not np.any(c[1:,2:4]),'axis test conditions')
        return c
    check(L>=e.L,'test degree')
    g=rule(e.rad,L,max(30,2*L+8))
    J=1.-EPS*(e.mid+e.rad*g.x)
    J0=1.-EPS*e.mid
    B,D=pieces(g.x,e.rad,e.L)
    out=np.zeros((h.c,L+4,t))
    out[:,:4]=c[:,:4]
    out[0,:e.L+4]=c[0]
    for b in (0,1):
        ids=np.nonzero((h.pol==b)&(h.rows!=0))[0]
        if not len(ids):continue
        if b:
            T=(D[2]+8*EPS/J[:,None]*B[2]+20*(EPS/J[:,None])**2*B[1])*(J0/J[:,None])**4
        else:
            T=(D[0]+3*EPS/J[:,None]*B[0])*(J0/J[:,None])**3
        out[ids,4:]=(g.project[b]@T)@c[ids]
    return out


class Loads:
    """Load each observation once at its joint or interior coordinate."""
    def __init__(self,plist,rows=None):
        self.cells=defaultdict(list)
        self.t=1 if rows is None else len(rows)
        if rows is None:
            self.cells[0].append((0,(-1,0,False),0,1.))
        else:
            for j,(b,k) in enumerate(rows):
                for (tag,y,u),val in zip(b.keys,b.P[k],strict=True):
                    self.cells[y].append((j,tag,u,val))
        starts={p.l for p in plist}
        check(set(self.cells)<=starts,'unassigned observation')
        m=max([p.h.M for p in plist]+[abs(v[1][0]) for q in self.cells.values() for v in q])
        n=max([p.h.N for p in plist]+[v[1][1] for q in self.cells.values() for v in q])
        self.h=bigger(m,n)
        self.groups=rulebook(self.h)
        self.gmax=int(self.groups.max()+1)
        self.ell=np.zeros((self.gmax,self.t))
        self.old=np.zeros((self.h.c,2,self.t))
        self.oldscale=0.
        self.energy=0.
        self.loss=np.zeros(4)
        self.bub=0.
        self.stats=[]
        self.traces=None
        self.y=None

    def add(self,p,u,z,energy,loss,debug=False):
        h=self.h
        fh=p.e.h
        check(self.y in (None,p.l),'test radial partition adjacency')
        self.y=p.r
        idx=matching(h,fh)
        cnt=np.zeros_like(self.old)
        cnt[idx]=u[:,:2]
        if self.traces is None:
            check(not np.any(cnt[1:]),'outer test traces')
        else:
            check(np.array_equal(cnt,self.traces),'test interior traces')
        if not p.l:
            check(not np.any(cnt[0]),'test pin')
        cnt[:]=0.
        cnt[idx]=u[:,2:4]
        if p.axis:
            check(not np.any(cnt[1:]),'test axis conditions')
        self.traces=cnt
        ext=self.old
        keep=matching(h,p.h)
        # Work with signed endpoint forces before taking any absolute values.
        ext[keep]+=z[:,:2]
        new=np.zeros_like(ext)
        new[keep]=z[:,2:4]
        self.old=new
        weight=piola(h,p.l)
        mag=robust(z)
        error=self.oldscale+mag
        self.oldscale=mag
        skipped=[]
        for j,tag,slot,val in self.cells[p.l]:
            error+=abs(val)
            if slot<2:
                ext[h.resize[tag],slot,j]-=val
                continue
            idx=p.h.resize.get(tag,-1)
            if idx<0 or slot+2>=z.shape[1]:
                skipped.append((h.resize[tag],val))
            else:
                z[idx,slot+2,j]-=val
        if not p.l:
            order=(-1,0,False)
            phase=1000.*u[p.e.h.resize[order],0]
            ext[h.resize[order],0]+=phase
            error+=robust(phase)
        ext[h.pol,0]/=h.k[h.pol,None]
        ext*=np.sqrt(weight[:,None,None])
        v=(ext*ext).sum(axis=1)
        add=np.zeros_like(self.ell)
        np.add.at(add,self.groups,v)
        self.ell+=np.sqrt(add+1.e-280)
        raw=(z[:,4:]*z[:,4:]).sum((1,2))
        D=(raw*p.a)*.5
        extra=0.
        if skipped:
            coeff=interior(h,p.l,p.r)
            extra=.5*sum(coeff[i]*a*a for i,a in skipped)
        self.bub+=float(D.sum())+extra
        self.energy+=energy
        self.loss[:3]+=loss
        self.loss[3]+=256*U*error*max(1.,p.rows)
        if debug:
            g=np.bincount(self.groups,weights=v.sum(1))
            ib=int(np.argmax(g))
            vv=int(np.argmax(D))
            self.stats.append((p.l,round(float(np.sqrt(energy)),5),robust(ext),
                float(np.sqrt(D.sum()+extra)),float(np.sqrt(extra)),
                tuple(float(a) for a in loss),divmod(ib,h.N+1),p.h.tags[vv]))

    def finish(self):
        check(self.y==prof.AXIS and 0 in self.cells,'test range')
        return inflate(np.array([np.sqrt(self.energy+1.e-280),robust(self.ell),np.sqrt(self.bub+1.e-280),*self.loss]),10**8)


def additional(e,extra=4):
    if e.r==prof.AXIS:return 0
    return extra+int(e.l>=6.5)*4+int(e.l>=7.)*4


class Check:
    def __init__(self,p,profile="dyadic16",extra=4,verbose=False):
        self.p=p
        if isinstance(profile,str) and not profile.endswith(".npz"):
            profile=PATH/(profile+".npz")
        q,c,s,bits=prof.read_dyadic(profile,lean=True)
        self.panels=[]
        sources=index_panels(q)
        t=monotonic()
        for sl,e in p.elements:
            t0,e0=sources[e.l,e.r]
            f=prof.Slab(e0,c[t0],s,bits)
            self.panels.append(Panel(e,f,e.L+additional(e,extra)))
            if verbose and len(self.panels)%20==0:
                print("init",e.l,len(self.panels),round(monotonic()-t,2),"mem",mem(),flush=True)
        self.completed=monotonic()-t
        if verbose:
            print("init time",self.completed,"mem",mem(),flush=True)

    def verify(self,z,native,rows=None,debug=False):
        check(z.dtype==np.float64 and z.shape[0]==self.p.size and z.ndim<=2,'adjoint dimensions')
        out=Loads(self.panels,rows)
        t=monotonic()
        z=z.reshape(self.p.size,out.t)
        for (sl,e),P in zip(self.p.elements,self.panels,strict=True):
            u=interpolate(e,z[sl],P.L,P.axis)
            f,E,loss=P.apply(native,u)
            out.add(P,u,f,E,loss,debug)
        R=out.finish()
        if debug:
            print("batch",out.t,"elapsed",monotonic()-t,"result",R,"mem",mem(),flush=True)
            print("largest by type",flush=True)
            for k in (2,3,5):
                key=(lambda v:max(v[5])) if k==5 else (lambda v:v[k])
                for v in sorted(out.stats,key=key,reverse=True)[:5]:
                    print(*v)
        return R


def check_pilot(profile="dyadic16",M=18,N=21,L=11,H=128.,extra=4):
    q,c,s,bits=prof.read_dyadic(PATH/(profile+'.npz'),lean=True)
    p=trial(q,M,N,L,H,edge=N)
    v=np.load("/private/tmp/c11-speed.npy")
    print("trial",p.size,"speed",v.size,flush=True)
    assert p.size==v.size
    native=Planes(2)
    try:
        job=Check(p,profile,extra,True)
        job.verify(v,native,debug=True)
    finally:
        native.close()


if __name__=="__main__":
    check_pilot()

