"""Upper bound on the strain of the short base in the wave inverse test."""

from fractions import Fraction as Q
from math import comb, isqrt
import numpy as np

from proofs.recheck_roll import ceilroot, dy, require
from .roll import Ball


def cosines(M):
    """cos(k*pi/M) by nested half angles and integer square roots."""
    require(M > 0 and M & (M-1) == 0, 'non-dyadic grid')
    s = 1 << 128
    c = [(s, s), (-s, -s)]
    while len(c) <= M:
        z = [(isqrt(s*(s+l)//2), isqrt(s*(s+h)//2)+1) for l, h in c[:-1]]
        c = z+[(0, 0)]+[(-h, -l) for l, h in z[::-1]]
    a = [l for l, h in c]
    require(max(h-l for l, h in c) < 2**68, 'cosine interval')
    return Ball(np.array(a+a[-2:0:-1], float)/float(s), 2.**-51)


def poly_trig(u, den):
    """Coefficients of the same polynomial in cos(j theta) for y=cos(theta)."""
    n = u.shape[-1]
    t = np.zeros((n, n), object)
    for j in range(n):
        for k in range(0, j+1, 2):
            t[j, j-k] = (1+(k < j))*comb(j, k//2)*2**(n-j)
    return u @ t, den*2**n


def strain(engine, c, speed, M=512):
    # The engine is for the short base only.
    a, _ = engine.physical(c, speed)
    den = engine.v.F*engine.s
    a = a[:engine.N+1].copy()
    a[1:] *= 2
    q = 13*np.arange(len(a), dtype=object)[:, None]
    grid = cosines(M)
    def bound(u, d, sine):
        g, scale = poly_trig(u, d)
        n, j = np.indices(g.shape)
        second = sum((abs(g)*(n*n+j*j)).flat)
        remainder = Q(second, scale)*Q(22, 7)**2/(8*M**2)
        # Convert each exact quotient once. Check each rounding error by
        # rational comparison, including the zero coefficients.
        x = np.array([[v/scale for v in row] for row in g])
        r = 2.**-43
        require(all(abs(Q(float(y))-Q(v, scale)) <= Q(r) for y, v in zip(x.flat, g.flat)),
                'trigonometric coefficient radius')
        ij = np.arange(M+1)[:, None]
        C = grid[(ij*np.arange(g.shape[0])-(M//2 if sine else 0)) % (2*M)]
        D = grid[(np.arange(g.shape[1])[:, None]*np.arange(M+1)) % (2*M)]
        sample = (C @ Ball(x, r)) @ D
        return Q(float(sample.upper().max()))+remainder

    ux = bound(dy(a[:, 0]), den, False)
    uz = bound(-q*a[:, 0], 10*den, True)
    vy = bound(dy(a[:, 1]), den, False)
    # w_n is stored after removing i, so real w is a negative sine series.
    cross = bound(-q*a[:, 1]-10*dy(a[:, 2]), 10*den, True)/2
    B = ceilroot(ux**2+uz**2)/2+ceilroot(vy**2+cross**2)
    return B, (ux, uz, vy, cross)
