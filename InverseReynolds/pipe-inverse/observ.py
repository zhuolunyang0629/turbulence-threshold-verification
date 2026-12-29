"""Lower form and finite observations in Piola potential coordinates (pilot)."""
from bounds import *
from dataclasses import dataclass
from pathlib import Path
from large_r.localized.rational import basis
from large_r.localized.observe import labels
from functools import lru_cache
import scipy.linalg as la


def transition(y0,y1):
    """Bounds on |chi|, derivatives, when wholly inside a transition interval."""
    t0=(min(abs(y0),abs(y1))-1.5)/2.5
    t1=(max(abs(y0),abs(y1))-1.5)/2.5
    assert t0>=0 and t1<=1
    t=min(t1,max(t0,.5))
    return t0*t0*(1.5-t0),t1*t1*(1.5-t1),1.2*t*(1-t),.48*max(abs(1-2*t0),abs(1-2*t1))


@lru_cache(None)
def cut(m,n,row):
    """Diagonal terms in the radial derivative and mass, off-diagonal mass."""
    l,r,x,y,z,s,A0,B0,D0,G,UL,UR,DU=row
    p,q=m*A,n*B
    h0,h1=1.-r*EPS,1.-l*EPS
    top=max(abs(l),abs(r))
    gain=loss=0.
    if top>4:
        assert not m
        gain=-.002
        alpha=15/16-GAMMA
    elif top>1.5:
        alpha=1-3/32-GAMMA
        gain=-G/8
        if m:
            c0,c1,d,e=transition(l,r)
            iaxis=n==0 and m%2
            k=np.hypot(p,q/h1)
            k0=min(2*A,np.hypot(A,B/h1))
            fac=0. if iaxis else 1./k
            zeta=(c1+fac*d)/p
            D=(d*(2+3*EPS*fac/h0)+e*fac)/p
            G1=UL if l>0 else -UR
            G2=UR if l>0 else -UL
            gain+=c0*G1-(A0+D0/A)*(c1+d/k0)
            gain-=DU*c1/(2*p)+(2*G+8*B0**2)*zeta**2+4*D**2
            loss=fac**2*(G2*(e+d*EPS/h0)+3*DU*d)/2
    else:
        alpha=1-GAMMA
    if not m and not n:
        return (alpha*h0,0.,0.,(gain-x)*h1,0.,0.,0.)
    # Bound (J^-1 f)' by the derivative and value of f.
    # alpha*(1-theta) retained for radial derivative.
    theta=1/16
    dx=dy=alpha*(1-theta)/h1
    dz=alpha*h0
    F=alpha*(p*p+(max(0.,q-EPS)/h1)**2)
    Delta=alpha*((1/theta-1)*(EPS/h0)**2)
    cross=s*.5*(1/h0+1/h1)
    diff=abs(s)*.5*(1/h0-1/h1)
    def denom(t):
        return min(t/h1,t/h0)
    mx=denom(gain-x+F-Delta)-diff
    my=denom(gain-y+F-loss-Delta)-diff
    mz=min((gain-z+F)*h0,(gain-z+F)*h1)
    return dx,dy,dz,mx,my,mz,cross


def worst(q):
    dx,dy,dz,mx,my,mz,s=q
    return max(0.,(abs(s)-mx)/dx,(abs(s)-my)/dy if dy else 0.,-mz/dz if dz else 0.)


def rules(rows):
    for row in rows:
        l,r=row[:2]
        mu=max(worst(cut(m,n,row)) for m in range(4 if l>=-4 and r<=4 else 1) for n in range(3))
        # Reserve one-half of each radial derivative for the Legendre tail.
        J=next(u for u in range(4,64) if u*(u+1)*.5>mu*((r-l)/2)**2)
        yield ((l,r),J)


@lru_cache(None)
def tables(r,J):
    # First index toroidal, normal potential, derivative of normal potential.
    W,b=basis(float(r),J)
    s=np.r_[np.ones(4),np.full(J,np.sqrt(r))]
    V=np.asarray(W,float)/b*s[None,:,None]
    B,D=V[:3],V[3:]
    j=np.arange(J+4)
    w=2*r/(2*j+1)
    keep=j<J
    T=np.zeros((J+4,J+4))
    T[j[:-1],j[1:]]=(j[:-1]+1)/(2*j[:-1]+1)
    T[j[1:],j[:-1]]=j[1:]/(2*j[1:]+1)
    SD=D@T
    # The first missed radial moment of D0 or D2 has degree J+1 or J+2,
    # except D1 with degree J+1. Keep degrees 0,...,J.
    M=np.zeros((4,3,3,J+4,J+4))
    for i in range(3):
        for k in range(3):
            M[0,i,k]=(B[i]*(w*keep))@B[k].T
            M[1,i,k]=.5*((D[i]*(w*(j<=J)))@D[k].T+
                         (SD[i]*(w*keep))@SD[k].T+
                         (B[i]*(w*keep*j*(j+1)/r**2))@B[k].T)
            M[2,i,k]=(B[i]*w)@B[k].T
            M[3,i,k]=(D[i]*w)@D[k].T
    return M


@lru_cache(None)
def textures(m,n):
    """[(tag,shape,component,factor,output X phase)]. Z phase fixed per component."""
    tags=labels(m,n)
    k=np.hypot(m*A,n*B)
    p,q=(m*A/k,n*B/k) if k else (0.,0.)
    out=[]
    for i,(mu,_,pol) in enumerate(tags):
        if pol:
            out.append((i,1,1,k,mu))
            if m:
                out.append((i,2,0,-np.sign(mu)*p,-mu))
            if n:
                out.append((i,2,2,-(-1)**m*q,mu))
        elif n:
            out.append((i,0,0,q,mu))
            if m:
                out.append((i,0,2,(-1)**m*np.sign(mu)*p,-mu))
        elif not m:
            out.append((i,0,0,1.,0))
        else:
            assert m%2
            out.append((i,0,2,1.,mu))
    return tags,out


def panel(m,n,row,J):
    l,r=row[:2]
    C=cut(m,n,row)
    assert .5*J*(J+1)>worst(C)*((r-l)/2)**2
    tags,parts=textures(m,n)
    n0=len(tags)
    N=J+4
    M,E,U,V=tables(.5*(r-l),J)
    out=np.zeros((3,n0*N,n0*N))
    for i,a,c,w,p in parts:
        I=slice(i*N,(i+1)*N)
        for j,b,d,v,q in parts:
            if p!=q:continue
            K=slice(j*N,(j+1)*N)
            if c==d:
                out[0,I,K]+=w*v*(C[c+3]*M[a,b]+C[c]*E[a,b])
                out[1,I,K]+=w*v*U[a,b]
                out[2,I,K]+=w*v*V[a,b]
            elif c+d==1:
                out[0,I,K]+=w*v*C[6]*M[a,b]
    return out


@dataclass
class Block:
    m: int
    n: int
    keys: list
    P: np.ndarray
    eigen: np.ndarray
    extra: bool=False


def indexer(tags,l,r,J):
    for i,tag in enumerate(tags):
        for k in range(J+4):
            if k in (1,3) and not tag[2]:continue
            y=r if k in (2,3) else l
            if (tag==(0,0,False) and y==0 and k<4):continue
            yield (tag,y,k if k<2 else k-2),i*(J+4)+k


def assemble(m,n,rows,orders,beta):
    keys={}
    tags,_=textures(m,n)
    data=[]
    for row in rows:
        l,r=row[:2]
        if m and (l<-4 or r>4):continue
        J=orders[l,r]
        ids=[];loc=[]
        for key,u in indexer(tags,l,r,J):
            ids.append(keys.setdefault(key,len(keys)))
            loc.append(u)
        data.append((row,J,np.ix_(ids,ids),np.ix_(loc,loc)))
    M=np.zeros((3,len(keys),len(keys)))
    for row,J,out,loc in data:
        M[:,*out]+=panel(m,n,row,J)[:,*loc]
    if m==1 and not n:
        idx=keys[((-1,0,False),0,0)]
        M[0,idx,idx]+=beta
    return list(keys),M


def block(m,n,rows,orders,beta=1000.,margin=2.**-17,mass=1.e-4):
    keys,(U,H,D)=assemble(m,n,rows,orders,beta)
    T=(U+U.T)*.5
    R=H+mass*D
    W=len(keys)
    L=T-3*margin*np.eye(W)
    u,v=la.eigh(L,R,subset_by_value=(-np.inf,0.),check_finite=False)
    P=np.sqrt(-u)[:,None]*(v.T@R)
    return Block(m,n,keys,P,u)


def load(path=Path(__file__).resolve().parents[1] / "pipe-analysis" / "compact.dat"):
    """Use the supplied slab bounds to select orders for the proposed tests."""
    return list(map(tuple,np.loadtxt(path)))


def observations(rows,orders=None,verbose=False):
    if orders is None:
        orders=dict(rules(rows))
    count=0
    start=monotonic()
    if verbose:
        print("orders",list(orders.values()),flush=True)
    for m in range(41):
        counts=[]
        for n in range(50):
            if not any(worst(cut(m,n,row))>0. for row in rows
                       if not m or (row[0]>=-4 and row[1]<=4)):
                continue
            b=block(m,n,rows,orders)
            u=len(b.P)
            if u:
                counts.append((n,u))
                count+=u
                yield b
        if verbose and counts:
            print(m,count,counts,'t %.3g'%(monotonic()-start),flush=True)


if __name__=="__main__":
    o=list(observations(load(),verbose=True))
    print("number",sum(len(b.P) for b in o),"max",max(len(b.P) for b in o))


def traces(nmax=40):
    yield Block(0,0,[((0,0,False),-10.,0),((0,0,False),6.,0)],np.diag([.25,.0625]),np.zeros(2),True)
    J=1.+10*EPS
    for n in range(1,nmax+1):
        a=7500./(n**1.5)
        ids=[((0,n,True),-10.,j) for j in (0,1)]
        yield Block(0,n,ids,a*np.diag([n*B/J,-1.]),np.zeros(2),True)


def lookup(p):
    ids={}
    for sl,e in p.elements:
        i,t=np.divmod(e.which,e.L+4)
        for jj,(a,c) in enumerate(zip(i.tolist(),t.tolist())):
            y=e.r if c in [2,3] else e.l
            key=(e.h.tags[a],y,c if c<2 else c-2)
            v=sl.start+jj
            assert ids.setdefault(key,v)==v
    return ids


def trace_power(p,x,S):
    t=monotonic()
    ids=lookup(p)
    b=Border(p,x,S)
    print("new time",monotonic()-t)
    for l in traces(4):
        for P in l.P:
            r=np.zeros(p.size)
            ii=[ids.get(k,-1) for k in l.keys]
            if min(ii)<0:continue
            r[ii]=P
            v=b.fac.adjoint(r)
            print(l.n,P.round(1),float(np.sqrt(v@metric(p,v,-1))),"speed",v@b.col,"max",max(abs(v)),flush=True)


def projected_C(p,x,S,count=8):
    t=monotonic()
    ids=lookup(p)
    b=Border(p,x,S)
    rng=np.random.default_rng(20261222)
    print("new time",monotonic()-t)
    full=list(observations(load()))
    import itertools
    for m,blocks in itertools.groupby(full,key=lambda u:u.m):
        if m>p.M:break
        B=np.zeros((p.size,count))
        for l in blocks:
            ii=[ids.get(k,-1) for k in l.keys]
            ok=[i for i,j in enumerate(ii) if j>=0]
            rr=rng.choice([-1.,1.],size=(len(l.P),count))
            B[np.array(ii,dtype=int)[ok]]+=l.P[:,ok].T@rr
        q=b.fac.adjoint(B)
        y=np.array([v@metric(p,v,-1) for v in q.T])
        print("m",m,"C",np.sqrt(y.mean()),np.sqrt(y).round(2),flush=True)

