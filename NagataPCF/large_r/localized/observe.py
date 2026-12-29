"""Finite observations giving the negative part of the channel energy estimate."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh
from src.rig.roll import Ball,dot,inflate,norm,U
from src.rig.energy import check
from .envelope import POINTS
from .rational import basis
from .minor import cut,needed,radius

# Number of retained Legendre moments of velocity in the mass terms.
ORDERS=(5,)*6+(7,)*5+(10,)*4+(16,)


def orders(anti):
    return ORDERS[:6]+(8,8)+ORDERS[8:] if anti else ORDERS


@lru_cache(None)
def gram(r,J):
    # Local shape tables with their common interior sqrt(r) restored.
    W,b=basis(float(r),J)
    s=np.r_[np.ones(4),np.full(J,np.sqrt(r))]
    V=np.asarray(W,float)/b*s[None,:,None]
    c=Ball(V,inflate(8*U*abs(V)))
    B,D=c[:3],c[3:]
    top=J+4
    j=np.arange(top)
    w=2*r/(2*j+1)
    keep=j<J
    T=np.zeros((top,top))
    T[j[:-1],j[1:]]=(j[:-1]+1)/(2*j[:-1]+1)
    T[j[1:],j[:-1]]=j[1:]/(2*j[1:]+1)
    # D s in scalar Legendre coefficients.
    SD=D@Ball(T,3*U*abs(T))

    def inner(v,u,weights):
        a=Ball(weights,inflate(8*U*abs(weights)))
        return (v*a)@Ball(u.x.T,u.r.T)

    M={}
    E=[]
    F=[]
    for i in range(3):
        for l in range(3):
            M[i,l]=inner(B[i],B[l],w*keep)
        first=inner(D[i],D[i],w*(j<=J if i==1 else 1))
        second=inner(SD[i],SD[i],w*keep)
        third=inner(B[i],B[i],w*(keep*j*(j+1))/(r*r))
        E.append(.5*(first+second+third))
        F.append(inner(D[i],D[i],w))
    return M,E,F


def labels(m,n,anti=False,plain=False):
    phases=[m,-m] if m else [0]
    pol=[False,True] if n else [m!=0 and (plain or (m+int(anti))%2==0)]
    return [(j,n,v) for v in pol for j in phases]


def minor_matrix(m,n,j,anti=False,model=None):
    """Local quadratic form, in the normalization of the numerical coordinates."""
    points=getattr(model,'points',POINTS)
    r=(points[j+1]-points[j])/2
    J=(orders(anti) if model is None else model.orders)[j]
    g=J+4
    p,q=(.75 if model is None else model.ax)*m,1.5*n
    k=p*p+q*q
    a,x,y,z,s,t,l=(cut(j,m,n,anti) if model is None else model.cut(j,m,n))
    rhs=radius(j,m,n,anti) if model is None else model.radius(j,m,n)
    check(.5*a*J*(J+1)/r**2>=rhs,'Legendre tail')
    mat,E,F=gram(r,J)
    tags=labels(m,n,anti,getattr(model,'plain',False))
    w=g*len(tags)
    Q=np.zeros((w,w))
    B=np.zeros_like(Q)
    D=np.zeros_like(Q)
    C=np.zeros_like(Q)
    for i,(mu,_,pol) in enumerate(tags):
        tasks=[1,2] if pol else [0]
        for b in tasks:
            # v_x phase, kbar times its normalized coefficient,
            # and the kbar times wall-normal coefficient.
            def component(b0,mu0):
                if b0==0:
                    return mu0,(q if k else float(not anti)),0.
                if b0==1:
                    return mu0,0.,k
                return -mu0,(-p if mu0>0 else p),0.
            ri,u,v=component(b,mu)
            K=k if b==1 else 1.
            islot=slice(g*i,g*(i+1))
            for h,(mv,_,pl) in enumerate(tags):
                kslot=slice(g*h,g*(h+1))
                for c in ([1,2] if pl else [0]):
                    rj,U0,V0=component(c,mv)
                    same=(i==h and b==c)
                    if not same and ri!=rj:
                        continue
                    # The four entries of the strain minorant and the
                    # additional wall-normal correction.
                    f=(z-x)*u*U0+(z-y-l)*v*V0+s*(u*V0+v*U0)
                    A=f/(k if k else 1.)
                    term=mat[b,c]*Ball(A,inflate(32*U*abs(A)))
                    if same:
                        k0=Ball(k,inflate(8*U*k))
                        g0=Ball(K,inflate(8*U*K))
                        term=term+g0*(a*E[b]+(a*k0+t-z)*mat[b,c])
                        # Metric for the proposals only.
                        D[islot,islot]+=K*mat[b,c].x
                        C[islot,islot]+=K*F[b].x
                    Q[islot,kslot]+=term.x
                    B[islot,kslot]+=term.r+4*U*abs(Q[islot,kslot])
    return Q,inflate(B,1000),D,C


@dataclass
class Block:
    m:int
    n:int
    keys:list
    P:np.ndarray
    discrepancy:float

    def mapped(self,d,permit_missing=False):
        """Coordinates in a numerical test mesh, or -1 for an absent coordinate."""
        q=lookup(d)
        ids=np.array([q.get(k,-1) for k in self.keys])
        if not permit_missing:
            check((ids>=0).all(),'missing coordinates of observations')
        return ids


@lru_cache(3)
def lookup(d):
    i,j,k=d.coordinates()
    return {(d.angles.tags[int(a)],int(b),int(c)):s for s,(a,b,c) in
            enumerate(zip(i,j,k))}


def permitted(tag,j,t,anti=False):
    m,n,pol=tag
    if not pol and t==1:
        return False
    if j or t>1:
        return True
    par=((1 if (n==0 and (m or anti) and not pol) else (-1)**(n+1))
         *(-1 if m<0 else 1)*(-1 if anti else 1))
    return (par>0)==(t==0)


def assemble(m,n,anti=False,model=None):
    data=[]
    keys={}
    tags=labels(m,n,anti,getattr(model,'plain',False))
    js=orders(anti) if model is None else model.orders
    count=getattr(model,'wave_stop' if m else 'mean_stop',10 if m else 16)
    allowed=getattr(model,'permitted',permitted)
    for j,J in enumerate(js[:count]):
        ids=[];loc=[]
        for i,tag in enumerate(tags):
            for k in range(J+4):
                q=j+int(k in (2,3))
                t=k if k<2 else k-2
                if allowed(tag,q,t,anti):
                    ids.append(keys.setdefault((tag,q,t),len(keys)))
                    loc.append(i*(J+4)+k)
        data.append((np.ix_(ids,ids),np.ix_(loc,loc)))
    W=len(keys)
    M=np.zeros((4,W,W))
    for j,(out,keep) in enumerate(data):
        for a,X in zip(M,minor_matrix(m,n,j,anti,model)):
            a[out]+=X[keep]
    M[1]=inflate(M[1]+4*U*abs(M[0]),1000)
    return list(keys),M


def observations(m,n,mass=1.e-4,margin=2.**-18,anti=False,model=None):
    keys,(A,R,B,C)=assemble(m,n,anti,model)
    W=len(keys)
    T=.5*(A+A.T)
    H=T-3*margin*np.eye(W)
    # Untrusted negative eigenspace in a metric favoring smooth loads.
    M=B+mass*C
    u,v=eigh(H,M,subset_by_value=(-np.inf,0.))
    P=np.ascontiguousarray(np.sqrt(-u)[:,None]*(v.T@M))
    L=np.linalg.cholesky(T+P.T@P-2*margin*np.eye(W))
    error=A+dot(P.T,P)-dot(L,L.T)-2*margin*np.eye(W)
    mag=norm(Ball(A))+norm(Ball(L))**2+norm(Ball(P))**2+W
    loss=float(inflate(norm(Ball(error))+norm(Ball(R))+16*W*U*mag,10000))
    check(loss<margin,'energy comparison %.5g for (%d,%d)'%(loss,m,n))
    return Block(m,n,keys,P,loss)


def trace():
    """Two poloidal traces per exterior correction and one mean value."""
    out=[]
    for n in range(7):
        if n==0:
            q=[((0,0,False),16,0)]
            P=np.array([[.5]])
        else:
            # psi (times q) and psi' at Y=10.
            q=[((0,n,True),16,t) for t in [0,1]]
            b=1.5*n
            a=1+int(np.sqrt(3*165**2/b**3))
            check(a*a*b**3>3*165**2,'lifting weight')
            P=a*np.diag([b,1.])
        out.append(Block(0,n,q,P,0.))
    return out


def all_observations(anti=False,**kw):
    out=trace()
    for m in range(33):
        for n in range(17):
            if needed(m,n,anti):
                r=observations(m,n,anti=anti,**kw)
                if len(r.P):
                    out.append(r)
    return out


if __name__=='__main__':
    o=all_observations()
    print('number',sum(len(b.P) for b in o))
    print('comparison error',max(b.discrepancy for b in o))
    for m in sorted(set(b.m for b in o)):
        print(m,[len(b.P) for b in o if b.m==m])
