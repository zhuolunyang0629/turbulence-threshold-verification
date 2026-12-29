"""Enclosed Gauss-Legendre quadrature for normalized wall integrals.

A numerical approximation suggests a dyadic bracket. Sign and order checks
with integers locate every root. Table entries are rounded with explicit radii.
"""

from decimal import Decimal, localcontext
from functools import lru_cache
from fractions import Fraction as Q

import numpy as np

from .energy import check
from .roll import Ball, U, inflate


def refine(t, n):
    """Newton proposal only."""
    with localcontext() as ctx:
        ctx.prec = 70
        z = Decimal(float(t))
        for _ in range(4):
            u, v = Decimal(1), z
            for j in range(1, n):
                u, v = v, ((2*j+1)*z*v-j*u)/(j+1)
            z -= v*(1-z*z)/(n*(u-z*v))
        return int(z*(1 << 144))


def leg(x, s, n):
    """P_j(x/s) times (2s)^j. s is a power of two."""
    p = [1, 2*x]
    for j in range(1, n):
        a, r = divmod((2*j+1)*2*x*p[-1]-4*s*s*j*p[-2], j+1)
        check(not r, 'nonintegral recurrence')
        p.append(a)
    return p


@lru_cache(None)
def gauss(n):
    """Table P_k(y_j) with k<n and positive weights summing to one."""
    check(2 <= n <= 512, 'wall quadrature length')
    guesses = np.polynomial.legendre.leggauss(n)[0]
    s = 1 << 144
    P = np.empty((n, n))
    W = np.empty(n)
    prev = -s
    for i, t in enumerate(guesses):
        a = refine(t, n)
        lo, hi = a-2, a+2
        check(prev < lo < hi < s, 'wall brackets overlap')
        prev = hi
        p = leg(lo, s, n)
        check(p[n]*leg(hi, s, n)[n] < 0, 'missing root')
        # Markov gives |P_j'| <= j^2 since |P_j| <= 1.
        err = Q(4*n*n, s)
        for k in range(n):
            P[k, i] = p[k]/(2*s)**k
        r = abs(Q(p[n-1], (2*s)**(n-1)))
        check(r > err, 'bad weight denominator')
        low = (1-Q(max(abs(lo), abs(hi)), s)**2)/(n*(r+err))**2
        high = (1-Q(max(0, lo, -hi), s)**2)/(n*(r-err))**2
        W[i] = float(low)
        check(low > 0 and max(abs(Q(W[i])-low), abs(Q(W[i])-high)) <=
              2*Q(U)*Q(W[i]), 'quadrature weight')
    return Ball(P, inflate(2*U*abs(P)+2.**-118)), Ball(W, inflate(2*U*W))


def short_dot(a, b):
    """Real matrix product by short explicit inner products followed by sums."""
    n = b.shape[0]
    check(a.shape[-1] == n and n <= 512, 'short product length')
    k = int(np.ceil(np.sqrt(n)))
    v = np.zeros(a.shape[:-1]+(b.shape[1],))
    for i in range(0, n, k):
        v += np.einsum('...ik,kj->...ij', a[..., i:i+k], b[i:i+k], optimize=False)
    return v


def transform(a, b):
    """Enclose a @ b. Each product sees at most k+k summation steps."""
    check(a.x.ndim >= 2 and b.x.ndim == 2, 'expected a matrix')
    k = int(np.ceil(np.sqrt(b.x.shape[0])))
    mid = short_dot(a.x, b.x)
    # The positive majorants can use ordinary einsum summation.
    def mul(x, y):
        return np.einsum('...ik,kj->...ij', x, y, optimize=False)
    r = mul(abs(a.x)+a.r, b.r)+mul(a.r, abs(b.x))
    r += (2*k+4)*U*mul(abs(a.x), abs(b.x))
    return Ball(mid, inflate(r, 1024))
