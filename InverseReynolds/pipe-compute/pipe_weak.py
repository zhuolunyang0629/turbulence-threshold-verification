"""Complete weak-force projection on the bulk slabs of the pipe trial.

All polynomial operations and test projections use Python integers. The
only nonexact inputs are the enclosed horizontal flux moments of pipe_flux.
"""
from pipe_flux import *
from large_r.localized.rational import differentiate
from large_r.localized.angles import Angles
from math import comb

@lru_cache(32)
def gaunt(n,m):
    """Normalized integral of P_i P_j P_k in one integer table."""
    v=n+m-1
    binom=[comb(2*j,j) for j in range(v)]
    denom=[(2*j+1)*binom[j] for j in range(v)]
    d=lcm(*denom)
    g=np.zeros((n,v,m),dtype=object)
    for i in range(n):
        for k in range(m):
            for j in range(abs(i-k),i+k+1,2):
                b=(i+j+k)//2
                g[i,j,k]=binom[b-i]*binom[b-j]*binom[b-k]*(d//denom[b])
    return g,d

def product_moments(a,u):
    """Legendre moments of the product of a field by a mean polynomial."""
    g,d=gaunt(a.num.shape[-1],u.num.shape[-1])
    mat=g@u.num
    b=a.num@mat
    return Ray(b,a.den*d*u.den)

def moments(a):
    k=2*np.arange(a.num.shape[-1])+1
    d=lcm(*map(int,k))
    w=np.array([d//int(i) for i in k],dtype=object)
    return Ray(a.num*w,a.den*d)

def from_moments(a):
    k=2*np.arange(a.num.shape[-1])+1
    return Ray(a.num*k.astype(object),a.den)

def pol_gradient(h):
    """All raw test contributions by physical row and derivative column.

    (i,j,shape,Y derivative,J^-power,angular rows,x,z,factor)
    The factor denominator is 22*unit(h)^3. Axial mean is omitted.
    """
    D=unit(h)
    for i,parts in enumerate(raw_texture(h)):
        p=int(i<2)
        for T in parts:
            for j in range(3):
                s,k,m,n,w=differentiate(T,j,h)
                keep=(w!=0)&(k!=0)
                if np.any(keep):
                    yield i,j,s,int(j==1),p+int(j==2),k[keep],m[keep],n[keep],w[keep]*22
            s,k,m,n,w=T
            keep=(w!=0)&(k!=0)
            if not np.any(keep):continue
            K,M,N,F=k[keep],m[keep],n[keep],w[keep]*D*3
            if p:yield i,1,s,0,p+1,K,M,N,F
            if i>0:yield 3-i,2,s,0,p+1,K,M,N,F*(2*i-3)

@lru_cache(128)
def trial_tables(rad,K):
    """Six integer basis tables, including true width and raw slopes."""
    values,den=raw_basis(1.,K)
    out={}
    for s in range(3):
        for dy in (0,1):
            a=values[s+3*dy]
            scale=np.array([rad**(int(s>0 and j not in (0,2))-int(s==2)-dy)
                            for j in range(K+4)],dtype=object)
            v,d=integral_table(scale)
            out[s,dy]=Ray(a*v[:,None],den*d)
    return out

class TestShapes:
    """Primitives and J powers for all linear and quadratic force moments."""
    def __init__(self,f,K):
        self.l=f.l
        self.r=f.r
        self.K=K
        self.raw=trial_tables(f.rad,K)
        self.data={}
    def get(self,s,d,p,k):
        key=s,d,p,k
        if key not in self.data:
            v=self.raw[s,d]
            for _ in range(p):v=jtimes(v,self.l,self.r)
            v=v.pad(max(k,v.num.shape[-1]))
            self.data[key]=(v.num[:,:k].T,v.den)
        return self.data[key]

def angular_weights(m,n):
    return (4//((1+(m!=0))*(1+(n!=0)))).astype(object)

def linbulk(f,g):
    u=f if g is None else g
    a=product_moments(u.W,f.U)
    if g is not None:a=a+product_moments(f.W,g.U)
    b=moments(u.D).pad(a.num.shape[-1])
    (x,y),d=common(b,a)
    x=x.copy()
    x[0]-=y
    x[:,0]-=y
    return Ray(x,d)

def rawmean(f,u):
    return moments(jtimes(u.dmean,f.l,f.r))

def combine(projections,n,K):
    den=lcm(*(d for _,_,d in projections))
    q=np.zeros((n,K+4),dtype=object)
    for idx,z,d in projections:
        q[idx]+=z*(den//d)
    return Ray(q,den)

class Bulk:
    def __init__(self,native,f,g=None,cut=None):
        check(not f.axis,'axis supplied to bulk')
        v=f if g is None else g
        e=f.e
        h=f.h
        if cut is None:
            self.h=t=Angles(2*h.M,2*h.N,A,B)
            self.K=K=2*e.L+16
        else:
            self.h=t=Angles(cut[0],cut[1],A,B)
            self.K=K=cut[2]
        shapes=TestShapes(f,K)
        self.shapes=shapes
        flux=Flux(native,f,g)
        self.error=flux.error
        C=linbulk(f,g)
        mean=rawmean(f,v)
        coeff=22*unit(t)**3
        T=list(pol_gradient(t))
        L=C.num.shape[-1]
        N=flux.data.shape[-1]
        specs=[]
        for i,j,s,d,p,k,m,n,w in T:
            specs.append((i,j,k,m,n,w,shapes.get(s,d,2-p,L),shapes.get(s,d,3-p,N)))
        ex1=shapes.get(0,1,0,mean.num.shape[-1])
        ex2=shapes.get(0,1,3,N)
        den1=lcm(*(o[6][1] for o in specs),ex1[1])
        den2=lcm(*(o[7][1] for o in specs),ex2[1])
        dl=4*coeff*C.den*den1
        df=coeff*flux.den*den2
        dm=mean.den*ex1[1]
        D=lcm(dl,df,dm)
        out=np.zeros((t.c,K+4),dtype=object)
        lin=np.zeros_like(out)
        for i,j,k,m,n,w,U,V in specs:
            mask=(abs(m)<=h.M)&(abs(n)<=h.N)
            if np.any(mask):
                ids=h.coord(m[mask],n[mask])
                a=C.num[i,j,ids]
                z=multiply(a,U[0])
                fact=w[mask]*angular_weights(m[mask],n[mask])*(den1//U[1])
                lin[k[mask]]+=z*fact[:,None]
            for b in range(0,len(k),1024):
                r=slice(b,b+1024)
                z=multiply(flux.rows(i,j,m[r],n[r]),V[0])
                out[k[r]]+=z*(w[r]*(den2//V[1]))[:,None]
        a=np.zeros(1,dtype=int)
        out[0]+=multiply(flux.rows(0,1,a,a),ex2[0])[0]*(coeff*(den2//ex2[1]))
        out*=D//df
        out+=lin*(D//dl)
        out[0]+=multiply(mean.num[None,:],ex1[0])[0]*(D//dm)
        self.raw=Ray(out,D).times(f.r-f.l)

def numerical_scale(h,rad,L):
    m=np.sqrt((1+(h.m!=0))*(1+(h.n!=0)))/np.where(h.k>0,h.k,1.)
    w=np.broadcast_to(m[:,None],(h.c,L+4)).copy()
    w[:,4:]*=np.sqrt(float(rad))
    return w

def low_matrix(panel,e):
    idx=np.array([panel.h.resize[t] for t in e.h.tags])
    t=Ray(panel.raw.num[idx,:e.L+4],panel.raw.den)
    return t.decimal()*numerical_scale(e.h,rational_y(e.r)/2-rational_y(e.l)/2,e.L)

def test(path,indices,wpath=None):
    from pipe_linear import element_force,base_field
    p,c,s,bits=read_dyadic(path)
    x=floating(p,c,s,bits)
    if wpath:
        _,w,t,q=read_dyadic(wpath)
        z=np.ldexp(np.asarray(w,float),-q)/raw_weight(p)
    native=Native(1)
    t0=monotonic()
    for j in indices:
        sl,e=p.elements[j]
        f=Slab(e,c[sl],s,bits)
        g=Slab(e,w[sl],-(1<<q),q,base=False) if wpath else None
        b=Bulk(native,f,g)
        r=e.restrict(low_matrix(b,e))
        if wpath:
            u=element_force(e,z[sl],SHEAR,base=base_field(e,x[sl],SHEAR),speed=-1.)
            if e.phase is not None:u[e.phase]-=e.beta*z[sl][e.phase]
        else:u=element_force(e,x[sl],SHEAR)
        print('panel',j,'rows',b.h.c,b.K,'norm %.4g'%la.norm(u),'diff %.4g'%la.norm(r-u),
              'loss',float(b.error),'denbits',b.raw.den.bit_length(),
              'time %.3f'%(monotonic()-t0),flush=True)
    native.close()

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2].endswith('npz'):
        test(sys.argv[1],list(map(int,sys.argv[3:])),sys.argv[2])
    else:
        test(sys.argv[1],list(map(int,sys.argv[2:])))
