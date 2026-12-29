"""Unverified matrix-free solver for one streamwise harmonic over rolls.

The m=0 amplitude is real and in the scaled variables of Note 04. For m>0
store complex coefficients at +m and n>=0. Both horizontal components of
the basis carry the phase i. The z reflection sign is (-1)^m. None of the
linear algebra, FFTs or Gauss quadrature here is used as an enclosure.
"""

import numpy as np
import scipy.linalg as la
from scipy.fft import fft, ifft, next_fast_len
from scipy.sparse.linalg import LinearOperator, gmres
from numpy.polynomial.legendre import leggauss, legvander


class Mode:
    def __init__(self, m, N, L, order=None, anti=False, cell=None):
        self.m, self.N, self.L = m, N, L
        self.size = (2*N+1)*L
        self.p = p = 13*m/20 if cell is None else cell[0]*m
        self.q = q = 13*np.arange(N+1)/10 if cell is None else cell[1]*np.arange(N+1)
        k2 = p*p+q*q
        self.pivot = r = np.maximum(p, q) if m else np.where(q == 0, 1., q)
        self.y, self.w = y, w = leggauss(order or ((3*L+11)//2))
        w *= .5
        self.nz = next_fast_len(3*N+1)
        j = np.arange(L)
        P = legvander(y, L+3)
        def ip(j):
            return (P[:, j+1]-P[:, j-1])/(2*j+1)
        sd, st = np.ceil(np.sqrt(2*j+3)), np.ceil(np.sqrt(2*j+5))
        self.d = ip(j+1)*sd
        self.dt = ip(j+2)*st
        self.t = (ip(j+3)-ip(j+1))*st/(2*j+5)
        self.dy = (P[:, j+1]*sd, self.dt, P[:, j+2]*st)
        self.val = (self.d, self.t, self.dt)
        self.vectors = np.zeros((3, N+1, 3), complex)
        self.vectors[0, :, 0] = 1j*q/r if m else 1.
        self.vectors[0, :, 2] = -1j*p/r
        self.vectors[1, :, 1] = k2/r
        self.vectors[2, :, 0] = 1j*p/r
        self.vectors[2, :, 2] = 1j*q/r
        self.block = np.array([[max(0, 2*n-i) for n in range(N+1)]
                               for i in [0, 1, 1]])
        self.poloidal = bool(m and not (m+anti) % 2)
        if self.poloidal:
            self.vectors[0, 0] = 0
        else:
            self.vectors[1:, 0] = 0
        if anti and not m:
            # Positive n in the real mean has the extra phase i.
            # At n=0 only the spanwise component survives.
            self.vectors[:, 1:] *= 1j
            self.vectors[0, 0] = (0., 0., 1.)
        self.mult = np.array([1]+[2]*N)
        self.zsign = (-1)**(m+anti)*np.array([1., 1., -1.])
        self.dtype = np.dtype(complex if m else float)

        def gram(a):
            return a.T @ (w[:, None]*a)
        Gd, Gt, Gdt = map(gram, self.val)
        I = np.diag(sd**2/(2*j+3))
        J = np.diag(st**2/(2*j+5))
        blocks = []
        for n, k in enumerate(k2):
            f = self.mult[n]*(k/r[n]**2 if m else 1.)
            if n or self.poloidal:
                blocks.append(f*(J+2*k*Gdt+k*k*Gt))
            if n or not self.poloidal:
                blocks.append(f*(I+k*Gd))
        self.G = np.stack(blocks)
        self.R = np.linalg.cholesky(self.G).transpose(0, 2, 1).copy()
        self.Ri = np.linalg.inv(self.R)

    def multiply(self, blocks, x):
        return (blocks @ x.reshape(-1, self.L, 1)).ravel()

    def white(self, x):
        return self.multiply(self.R, x)

    def velocity(self, x):
        return self.multiply(self.Ri, x)

    def dual(self, f):
        return self.multiply(self.Ri.transpose(0, 2, 1), f)

    def spectral(self, x, dy=False):
        a = x.reshape(-1, self.L)
        shapes = self.dy if dy else self.val
        return sum((a[b] @ f.T)[:, :, None]*v[:, None, :]
                   for b, f, v in zip(self.block, shapes, self.vectors))

    def values(self, u):
        z = np.zeros((self.nz, len(self.y), 3), complex)
        z[:self.N+1] = u
        z[-self.N:] = self.zsign*u[:0:-1]
        return ifft(z, axis=0, norm='forward')

    def fields(self, x):
        u = self.spectral(x)
        z = np.zeros((self.nz, len(self.y), 3), complex)
        z[:self.N+1] = 1j*self.q[:, None, None]*u
        z[-self.N:] = -self.zsign*z[self.N:0:-1]
        return (self.values(u), self.values(self.spectral(x, True)),
                ifft(z, axis=0, norm='forward'))

    def project(self, f):
        u = fft(f, axis=0, norm='forward')[:self.N+1]
        u *= self.w[None, :, None]*self.mult[:, None, None]
        out = np.zeros((2*self.N+1, self.L), complex)
        for i, (a, v) in enumerate(zip(self.val, self.vectors)):
            h = np.einsum('nyc,nc->ny', u, v.conj()) @ a
            if i == 0:
                out[::2] = h
            else:
                out[0] += h[0]
                out[1::2] += h[1:]
        return out.ravel() if self.m else out.real.ravel()

    def linear(self, x, base, parameter, speed=0., R=200.):
        """Weak linearization in scaled roll or physical wave variables."""
        u, uy, uz = self.fields(x)
        A, Ay, Az = base
        f = (A[:, :, 1:2]*uy + A[:, :, 2:3]*uz +
             u[:, :, 1:2]*Ay + u[:, :, 2:3]*Az)
        if self.m:
            f += 1j*self.p*(R*self.y[None, :, None]+A[:, :, 0:1]-speed)*u
            f[..., 0] += (R-parameter)*u[..., 1]
            f[..., 1] += parameter*u[..., 0]
        else:
            f[..., :2] -= parameter*u[..., 1::-1]
        return self.multiply(self.G, x)+self.project(f)


def bordered_inverse(d, action, low_n=12, low_l=22, verbose=False):
    """Coarse inverse in white coordinates, identity on its complement."""
    q = min(low_n, d.N)
    j = min(low_l, d.L)
    ids = np.r_[np.flatnonzero(np.arange((2*q+1)*d.L) % d.L < j), d.size]
    n = d.size+1
    def op(x):
        f, a = action(d.velocity(x[:-1]), x[-1])
        return np.r_[d.dual(f), a]
    A = np.zeros((len(ids), len(ids)), d.dtype)
    v = np.zeros(n, d.dtype)
    for i, k in enumerate(ids):
        v[k] = 1
        A[:, i] = op(v)[ids]
        v[k] = 0
    lu = la.lu_factor(A)
    def pre(x):
        y = x.copy()
        y[ids] = la.lu_solve(lu, x[ids])
        return y
    def inverse(f, a):
        rhs = np.r_[d.dual(f), a]
        history = []
        x, info = gmres(LinearOperator((n, n), op, dtype=d.dtype), rhs,
                        M=LinearOperator((n, n), pre, dtype=d.dtype), rtol=1.e-11,
                        restart=45, maxiter=12, callback=history.append, callback_type='pr_norm')
        if verbose:
            print('harmonic', d.m, len(history), 'steps, input norm', la.norm(rhs),
                  'linear residual', la.norm(op(x)-rhs), flush=True)
        if info:
            raise ArithmeticError('untrusted GMRES did not converge')
        return d.velocity(x[:-1]), x[-1]
    return inverse
