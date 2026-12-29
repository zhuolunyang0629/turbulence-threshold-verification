"""Numerical consistency tests for the wide-channel proof computations."""
import unittest
import numpy as np
import scipy.linalg as la
from src.rig import fixed
from src.rig.planes import Planes
from large_r.localized import rational as rr
from large_r.localized.angles import Angles
from large_r.localized.action import action,tensor
from large_r.localized.adjoint import Panel
from large_r.localized.adjoint_tables import stiffness
from large_r.localized.elements import Element
from large_r.localized.mesh import common
from large_r.localized.rational import factor
from large_r.localized.residual import element
import large_r.localized.observe as ob
from large_r.localized.minor import cut,POINTS


def minorcheck(i,m,n,anti):
    a,x,y,z,s,t,g=cut(i,m,n,anti)
    K=(.75*m)**2+(1.5*n)**2
    h=Angles(m,n,.75,1.5,anti=anti)
    J=ob.orders(anti)[i]
    e=Element(h,POINTS[i],POINTS[i+1],J)
    A,B,D,C=ob.minor_matrix(m,n,i,anti)
    tags=ob.labels(m,n,anti)
    l=np.array([h.resize[g] for g in tags])
    w=np.random.default_rng(i+112).normal(size=(len(l),J+4))
    w[~h.pol[l],1]=0;w[~h.pol[l],3]=0
    L=np.zeros((h.c,J+4))
    L[l]=w
    # Coefficients using quadrature for velocity and y derivative
    U=h.velocity(e.g.fields(L))
    V=h.velocity([L@u.T for u in e.g.D])
    def leg(v,k):
        T=np.polynomial.legendre.legvander(e.g.x,k-1)
        return (v@((e.g.w[:,None])*T))/np.sqrt((2*e.rad)/(2*np.arange(k)+1))
    H=leg(U,J)
    dv=leg(e.g.x*V,J)
    def sq(t):return (t**2).sum()
    D0=sq(H)
    C0=sq(V*np.sqrt(e.g.w))
    E0=C0-sq(leg(V[1],J+5)[:,J+1:])
    E1=sq(dv)+sq(H*np.sqrt(np.arange(J)*(np.arange(J)+1))/e.rad)
    K0=.5*a*(E0+E1)+((a*K+t)*sq(H)-x*sq(H[0])-(y+g)*sq(H[1])-z*sq(H[2])+2*s*(H[0]*H[1]).sum())
    W=w.ravel()
    vals=[(W@q@W-z0)/(1+abs(z0)) for q,z0 in [(D,D0),(C,C0),(A,K0)]]
    return vals


def cross(native,m,n,l,y0,y1,anti):
    s=Element(Angles(m,n,.75,1.5,anti=anti),y0,y1,l)
    rng=np.random.default_rng(497)
    t=Element(Angles(m+1,n+2,.75,1.5),y0,y1,l+1)
    c=t.local(np.rint(rng.normal(size=t.size)*2**25)*2**-30)
    P=Panel(s,t,c,165)
    V=Element(P.h,y0,y1,P.K)
    x=np.zeros(V.dims)
    Q=Element(Angles(V.h.M,V.h.N,.75,1.5),y0,y1,P.K)
    x[common(Q.h,t.h),:t.L+4]=c
    w=Q.restrict(x/(rr.factor(Q.h)[:,None]*np.r_[np.ones(4),np.full(V.L,np.sqrt(V.rad))]))
    A=tensor(Q,w,165)
    z=rng.normal(size=(s.size,3))
    a,e,loss=P.apply(native,z,np.zeros_like(z))
    energy=sum(u@s.stiffness(u) for u in z.T)
    np.testing.assert_allclose(energy,e,rtol=5.e-13)
    for j in range(z.shape[-1]):
        x[:]=0.;x[P.map,:s.L+4]=s.local(z[:,j])
        exact=action(V,x,A,True)
        old=V.restrict(exact)
        new=V.restrict(a[:,:,j])
        assert la.norm(old-new)<1.e-12*la.norm(old)


def residual_pair(native,m,n,L,l0,r0):
    h=Angles(m,n,.75,1.5)
    z=Element(h,l0,r0,L)
    c=np.random.default_rng(123).normal(size=z.dims)*2.**-5
    c[~h.pol,1]=c[~h.pol,3]=0.
    c=np.rint(c*2**30)*2**-30
    t,H,b,r=element(native,z,c,165)
    R=Element(t,l0,r0,H.shape[1]-4)
    w=np.zeros(R.dims)
    w[common(t,h),:L+4]=c
    scale=factor(t)[:,None]*np.r_[np.ones(4),np.ones(R.L)*np.sqrt(z.rad)]
    W=R.restrict(w/scale)
    old=R.local(R.residual(W,165))
    num=np.array(H,float)/float(b)*scale
    assert la.norm(num-old)<1.e-12*la.norm(num)


class WideTests(unittest.TestCase):
    def test_minorants(self):
        # Compare the rational Legendre projection against Gauss sampling.
        for m,n in [(0,0),(0,1),(1,0),(2,0),(2,3),(1,4),(16,5)]:
            for j in range(10 if m else 16):
                for anti in (False,True):
                    e=minorcheck(j,m,n,anti)
                    self.assertLess(np.max(np.abs(e)),1.e-12)

    def test_integer_residual(self):
        u=fixed.Fixed(2)
        try:
            for v in [(2,1,4,.25,.5),(3,5,6,1.,1.5),(2,2,8,10.,12.)]:
                residual_pair(u,*v)
        finally:
            u.close()

    def test_native_adjoint(self):
        for q in [False,True]:
            native=Planes(2,quarters=q)
            try:
                for anti in (False,True):
                    cross(native,2,3,4,.25,.5,anti)
                    cross(native,4,2,6,4.,5.,anti)
            finally:
                native.close()

    def test_file_traces_and_element_norm(self):
        d,c,S=rr.profile()
        self.assertTrue(85.48<rr.verify_traces(d,c)<85.49)
        for sl,e in d.elements[::4]:
            G,r=stiffness(e.h,e.rad,e.L,e.L)
            self.assertLess(la.norm((G-e.stiff).ravel()),1.e-12*la.norm(G.ravel()))
