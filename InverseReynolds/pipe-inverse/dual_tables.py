"""Radial tables for checking weighted polynomial adjoint fields.

Shape coefficients correspond to normalized real Fourier functions.
The first four coefficients are joint values/slopes. Interior coordinates
multiply the rational primitives by sqrt(rad). The test polynomials are
J^3 D or J^4 P on every open annular slab, with specified physical traces.
"""
from discrete import *
from fractions import Fraction as Q
from src.rig.energy import check
from src.rig.roll import Ball,U,norm,inflate,transpose,rounded,stack
from src.rig.quadrature import gauss
from src.rig.adjoint_grid import root,Horizontal
from large_r.localized.adjoint import horizontal,packed as pack_dual
from large_r.localized.adjoint_tables import angles,round_table,matrix_error
from pipe_profile import (E,Ray,weighted_shapes,jdivide,jtimes,dY,endpoint,integral_table,
                          raw_basis)

def box(A):
    y=A.decimal()
    check(np.all(np.isfinite(y)) and np.max(np.abs(y))<1.e60,'radial range')
    return Ball(y,inflate(10*U*abs(y)))


def inv(j,l,r):
    return jdivide(j,l,r)  # includes exact remainder check


def shape(l,r,L,kind):
    return Ray(*weighted_shapes(l,r,L,kind))


def extend(a,k):
    return a.pad(k)


def add(a,b):
    n=max(a.num.shape[-1],b.num.shape[-1])
    return a.pad(n)+b.pad(n)

def sub(a,b):
    return add(a,b.times(-1))


def clamped_axis(l,r,L,pol):
    """Project onto admissible traces and remove the linear axial cusp."""
    h=shape(l,r,L,2 if pol else 0)
    h.num=h.num.copy()
    h.num[2:4]=0
    if pol:
        w=h
        for _ in range(3):w=dY(w,(r-l)/2)
        a=endpoint(w,1).num
        check(a[-1]>0,'last clamped derivative')
        h=Ray(a[-1]*h.num-a[:,None]*h.num[-1],a[-1]*h.den)
    return h


@lru_cache(256)
def radial(l,r,L):
    """Return exact Legendre arrays per (shape, physical component).

    Test gradient, scalar component of -Delta (apart from the p²,q²
    terms and angular derivative couplings), and pure trace derivatives.
    """
    check(l<r<=1/E and 1<=L<=96,'radial table dimensions')
    S=lambda c:jtimes(c,l,r)
    D=lambda c:dY(c,(r-l)/2)
    I=lambda c:inv(c,l,r)
    V={'mean':shape(l,r,L,0)}
    axis=r==1/E
    if not axis:
        d=shape(l,r,L,3)
        p=shape(l,r,L,4)
        val=[d,S(p),sub(S(D(p)),p.times(4*E))]
        for j,i in ((0,0),(0,2),(1,1),(2,0),(2,2)):
            v=S(S(val[j]))
            V[(j,i)]=S(v) if i==2 else v
    else:
        d=clamped_axis(l,r,L,False)
        p=clamped_axis(l,r,L,True)
        V[0,2]=d
        V[1,1]=I(p)
        V[2,0]=I(D(p))
    T={}
    for key,v in V.items():
        d=D(v)
        z={'v':v,'d':d,'left':endpoint(d,-1),'right':endpoint(d,1)}
        if key=='mean':
            z['lap']=D(S(d)).times(-1)
        else:
            i=key[1]
            if not axis or i:
                z['j']=I(v)
            a=add(d,z['j'].times(E)) if i else d
            z['lap']=sub(I(a).times(E),D(d))
            if not axis:z['jj']=I(z['j'])
        T[key]=z
    return T


def cell_tables(f,L,K):
    """Polynomial tables on a dyadic test element, with sqrt of radial weights."""
    l,r,rad=f.l,f.r,f.rad
    check(E==Q(3,22) and f.e.eps==EPS and 1<=f.e.L<=80,'parameters')
    arrays=radial(l,r,L)
    T,W=gauss(int(K))
    dw=root(round_table(float(2*rad))*W)
    scale=round_table(np.r_[np.ones(4),np.full(L,np.sqrt(float(rad)))])
    def at(v):
        n=v.num.shape[-1]
        check(n<=K,'polynomial degree for sampling')
        u=box(v)
        if u.x.ndim==1:return (u[None,:]@T[:n])[0]
        return u@T[:n]
    U0=at(f.U)
    dU=at(dY(f.U,rad))
    jnodes=at(Ray(*integral_table(np.asarray([1-E*f.mid,-E*f.rad],dtype=object))))
    out={}
    for key,k in arrays.items():
        for label,v in k.items():
            if label in ('left','right'):
                continue
            A=at(v)
            out[key,label]=transpose(A*dw)*scale
            if label=='v':
                out[key,'axial']=transpose(A*dw*U0)*scale
                out[key,'shear']=transpose(A*dw*dU)*scale
        out[key,'edges']=stack([-box(k['left']),box(k['right'])])*scale
    return out,jnodes,dw


def base_grid(f,K,nx,nz):
    """Physical fluctuations (excluding the full horizontal mean)."""
    h=f.h
    v=box(f.V)
    x,r=v.x.copy(),v.r.copy()
    x[:,0]=0
    r[:,0]=0
    check(not np.any(f.V.num[1:,0]),'base transverse mean')
    C=Ball(x,r)@gauss(int(K))[0][:v.x.shape[-1]]
    X=transpose(angles(h.M,nx,False))
    Z=angles(h.N,nz,True)
    def reshape(z):
        return z.transpose(0,2,1).reshape(3,K,h.nx,h.nz)
    B=X@Ball(reshape(C.x),reshape(C.r))@Z
    return B.x.transpose(0,2,3,1).copy(),float(inflate(np.max(B.r),1000))


def velocity_map(h,i,x,z):
    return pack_dual(h,3,i,x,z,i==2,i!=1)


def strain_map(h,i,j,x,z):
    row=((0,1,2),(1,3,4),(2,4,5))
    return pack_dual(h,6,row[i][j],x,z,(i==2)^(j==2),(i==1)^(j==1))


def groups(h,hout,axis=False):
    """Test potential to strain, axial differential operator, radial flux."""
    D=defaultdict(list)
    C=defaultdict(list)
    B=defaultdict(list)
    for i,parts in enumerate(h.texture):
        for s,indices,m,n,t in parts:
            for mean in (False,True):
                take=indices==0 if mean else indices!=0
                if not take.any():continue
                idx,x,z,a=[u[take] for u in (indices,m,n,t)]
                key='mean' if mean else (s,i)
                def add(L,b,j,x,z,coeff,d=None):
                    take=coeff!=0
                    if not np.any(take):return
                    w,r,k,c=[u[take] for u in (idx,x,z,coeff)]
                    if d is not None:
                        loc,g=strain_map(h,j,d,r,k)
                        if j==d:c=2*c
                    else:
                        loc,g=velocity_map(hout,j,r,k)
                    check(len(w)==len(np.unique(w))==len(np.unique(loc)),'angular partial permutation')
                    L[key,b].append((w,loc,c*g))
                add(D,'v',i,-x,z,-h.a*x*a,0)
                add(D,'d',i,x,z,a,1)
                add(D,'j',i,x,-z,-h.b*z*a,2)
                if i:
                    add(D,'j',3-i,x,z,(2*i-3)*EPS*a,2)
                add(B,'edges',i,x,z,a)
                add(C,'lap',i,x,z,a)
                if mean:
                    check(i==0 and not x.any() and not z.any(),'mean texture')
                    continue
                add(C,'v',i,x,z,(h.a*x)**2*a)
                if not axis:
                    add(C,'jj',i,x,z,(h.b*z)**2*a)
                    if i:
                        add(C,'jj',3-i,x,-z,2*(2*i-3)*EPS*h.b*z*a)
                add(C,'axial',i,-x,z,h.a*x*a)
                if not i:add(C,'shear',1,x,z,a)
    return D,C,B


def wall_force(h,f,K,jnode,dw):
    """Integrate the projected force against raw Piola potentials.

    Before multiplying by the Gauss tables drop Legendre coefficients >=K
    from the trial, with the factor J on the force whenever required.
    """
    r=f.rad
    zero=shape(f.l,f.r,K,0)
    one=shape(f.l,f.r,K,2)
    two=dY(one,r)
    T=gauss(int(K))[0]
    maps=defaultdict(list)
    for i,parts in enumerate(h.texture):
        for s,src,m,n,w in parts:
            t=src==0
            jweight=np.where(t,2,int(i==2))
            for weighted in (0,1,2):
                mask=(jweight==weighted)&(w!=0)
                if not mask.any():continue
                idx,x,z,c=[u[mask] for u in (src,m,n,w)]
                loc,g=velocity_map(h,i,x,z)
                check(len(idx)==len(np.unique(idx))==len(np.unique(loc)),'force partial permutation')
                maps[s,weighted].append((idx,loc,c*g))
    scale=round_table(np.r_[np.ones(4),np.full(K,np.sqrt(float(r)))])
    Qj=stack([round_table(float(1-E*f.l)),round_table(float(1-E*f.r))])
    for key,parts in maps.items():
        s,w=key
        B=[zero,one,two][s]
        g=box(B[:,:K])@T
        g=(g*(jnode if w==1 else 1.))*dw*scale[:,None]
        # Only the interpolating slots have either trace.
        j=stack([box(endpoint(B,-1)),box(endpoint(B,1))],axis=1)*scale[:,None]
        if w:j=j*Qj
        check(not np.any(j.x[4:]),'slope moments at endpoints')
        yield s,w,g,j,parts

def radial_quadrature(f,L,K):
    """Conservative degree bound for all force coefficients."""
    v=f.V.num.shape[-1]-1
    # Degree of V_test <= L+7, gradient <= L+7, base <= v.
    # An additional J can attach to the force. The first unrepresented
    # trial moment of d, psi or psi' starts at degree K.
    check(K>=L+v+9 and f.U.num.size<=v+1 and f.e.L<=80,'residual degree')
    return cell_tables(f,L,K)

def coefficients(f,L):
    return int(L+f.V.num.shape[-1]+8)

