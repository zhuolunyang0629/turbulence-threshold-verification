"""Exploratory one-streamwise-harmonic pencil. No interval assertions.

Coordinates are (u=p*axial velocity, v, w), P=p^2, K=p*R. The shear is
R*y. The signs follow Note 65, with T the first component of the roll.
Use the positive streamwise frequency and nonnegative spanwise indices.
S fixes the negative spanwise indices; H fixes the real phases.
"""
from functools import lru_cache
import gzip
import json
from math import comb
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss, legvander

ROOT = Path(__file__).resolve().parents[1]
BETA = 1.5
KAPPA = 112.5


@lru_cache(None)
def controls():
    a = json.loads(gzip.decompress((ROOT/'data/square-taylor.json.gz').read_bytes()))
    nodes = np.array(a['knots'])/4
    return nodes, np.array(a['control'])/float(1 << a['bits'])


def roll(h):
    """The degree-eight predictor. The first chart has divided variables."""
    nodes, coeff = controls()
    if h < 0 or h > 3.5:
        raise ValueError(h)
    i = max(0, int(np.searchsorted(nodes, h))-1)
    t = (h**2 if i==0 else h-nodes[i])/(nodes[i+1]-nodes[i])
    y = np.array([comb(8,j)*t**j*(1-t)**(8-j) for j in range(9)]) @ coeff[i]
    x = y[:-1].reshape(-1,38)
    if i==0:
        x[((np.arange(len(x))+1)//2) % 2 == 1] *= h
    return x, y[-1]


def strength(h):
    return roll(h)[1]**2


def amplitude(Q):
    return brentq(lambda h: strength(h)-Q, 0., 3.5)


def primitives(y,L):
    """Rationally scaled Fig. 65 primitives d,t,t' and derivatives."""
    a = legvander(y,L+3)
    j = np.arange(L)+2
    def integ(j):
        return (a[:,j+1]-a[:,j-1])/(2*j+1)
    sc = np.ceil(np.sqrt(2*j+1))
    sd = np.ceil(np.sqrt(2*j-1))
    t = (integ(j+1)-integ(j-1))*(sc/(2*j+1))
    tp = integ(j)*sc
    return (integ(j-1)*sd, t, tp), (a[:,j-1]*sd, tp, a[:,j]*sc)


def values(y,h):
    """Base fields with e^(i n beta z), nonnegative n, (n,component,y)."""
    x,b = roll(h)
    def evaluate(basis):
        d,t,tp = basis
        out = np.zeros((len(x)//2+1,3,len(y)),complex)
        out[:,0] = x[::2] @ d.T
        out[1:,1] = (BETA*np.arange(1,len(out))[:,None]*x[1::2]) @ t.T
        out[1:,2] = 1j*(x[1::2] @ tp.T)
        return out
    return b, *map(evaluate,primitives(y,x.shape[1]))


def columns(basis, n, odd, P, beta=BETA):
    """Trial and dual components (3,y,columns). Stokes orthogonal by type."""
    d,t,tp = basis
    O = np.zeros_like(d)
    q = n*beta
    if not n:
        if odd:
            A = B = np.stack([O,O,d])
        else:
            A = np.stack([1j*tp,t,O])
            B = np.stack([1j*tp,P*t,O])
    else:
        c = q+P/q
        A = np.stack([np.c_[d,1j*P/q*tp],np.c_[O,c*t],np.c_[-d/q,1j*tp]])
        B = np.stack([np.c_[d,1j/q*tp],np.c_[O,c*t],np.c_[-(P/q)*d,1j*tp]])
    phase = (1j)**((int(odd)+n+1+np.arange(d.shape[1])) % 2)
    phase = np.tile(phase, 1+int(n>0))
    return A*phase, B*phase


def index(n,L):
    return slice(max(0,2*n-1)*L,(2*n+1)*L)


def dot(test,trial,weight):
    return sum(a.conj().T @ (weight[:,None]*b) for a,b in zip(test,trial))


class Pencil:
    def __init__(self,N,L,odd=True,P=0.,M=18):
        self.N,self.L,self.odd,self.P,self.M = N,L,odd,P,M
        self.size = (2*N+1)*L
        self.y, wt = leggauss(L+27)
        self.w = wt/2
        self.trials,self.tests = [],[]
        self.stokes = np.zeros((self.size,self.size))
        self.scale = np.zeros(self.size)
        basis,dbasis = primitives(self.y,L)
        for n in range(N+1):
            A,B = columns(basis,n,odd,P)
            Ap,Bp = columns(dbasis,n,odd,P)
            s = index(n,L)
            G = dot(Bp,Ap,self.w)+(P+(n*BETA)**2)*dot(B,A,self.w)
            c = np.sqrt(G.diagonal().real)
            self.scale[s] = c
            self.stokes[s,s] = G.real/c[:,None]/c
            self.trials.append((A/c,Ap/c))
            self.tests.append(B/c)
        self.flip = ((-1.)**odd*np.array([1,1,-1]))[:,None,None]

    def matrix(self,h,K):
        """Multiply each weak row by the inverse of its spanwise multiplicity."""
        N,L,P = self.N,self.L,self.P
        b,U,dU = values(self.y,h)
        g = (1+np.sqrt(1-4*b*b*P/K**2))/2
        D = b*b/g
        out = self.stokes.copy()
        for ell,(A,Ap) in enumerate(self.trials):
            sl = index(ell,L)
            for l in ([ell,-ell] if ell else [0]):
                u,v,w = A if l>=0 else A*self.flip
                q = l*BETA
                for n in range(max(0,l-self.M),min(N,l+self.M)+1):
                    k = n-l
                    r = k*BETA
                    T,V,W = U[abs(k)]
                    Ty,Vy,Wy = dU[abs(k)]
                    if k<0:
                        W,Wy = -W,-Wy
                    ikf = 1j*K*(int(k==0)*self.y-(g/b)*T)+1j*q*W
                    C = ikf[None,:,None]*A+V[None,:,None]*Ap
                    if l<0:
                        C *= self.flip
                    C[0] += K*g*((int(k==0)-Ty/b)[:,None]*v-(1j*r/b*T)[:,None]*w)
                    C[1] += Vy[:,None]*v+(1j*r*V)[:,None]*w
                    if k==0:
                        C[1] += (D/K)*u
                    C[2] += Wy[:,None]*v+(1j*r*W)[:,None]*w
                    out[index(n,L),sl] += dot(self.tests[n],C,self.w).real
        return out


def normal(A):
    """Border vectors from an SVD. Returns left, right, next, least."""
    U,d,V = la.svd(A,full_matrices=False,check_finite=False)
    return U[:,-1],V[-1],d[-2],d[-1]


def crossing(pencil,K,h,verbose=False,tol=1.e-11):
    """Approximate a simple root by solving a bordered system."""
    l,r,d2,d = normal(pencil.matrix(h,K))
    b = np.r_[np.zeros_like(l),1.]
    def shoot(h):
        M = np.block([[pencil.matrix(h,K),l[:,None]],[r[None,:],np.zeros((1,1))]])
        return la.solve(M,b,assume_a='gen', check_finite=False)[-1]
    from scipy.optimize import newton
    h = newton(shoot,h,tol=tol,maxiter=15)
    if verbose:
        print(f'h={h:.13g} Q={strength(h):.13g} second~{d2:.6g} least~{d:.6g}')
    return h


if __name__=='__main__':
    for P, Q in [(0.,132.31),(.75**2,162.05)]:
        for N,L in [(6,16),(10,26),(14,36)]:
            h = crossing(Pencil(N,L,True,P),KAPPA,amplitude(Q),True)
            D = 2*strength(h)/(1+np.sqrt(1-4*strength(h)*P/KAPPA**2))
            print('P =',P,'D =',D,'Omega =',D*np.sqrt(P)/KAPPA)
