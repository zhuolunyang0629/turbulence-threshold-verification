"""The complete weak residual of a finite wave, including the omitted modes.

Use the physical perturbation and the phase convention of Note 06. The
output is a dual norm bound, not an existence assertion. Each input float
is an exact dyadic value. Matrix-free Newton does not enter the check.
"""

from math import isqrt
import sys

import numpy as np

from .energy import check
from .fourier import flux
from .quadrature import gauss, transform
from .roll import Ball, ball, inflate, join, rounded, stack, transpose


def ip(a):
    """Multiply the two real rows by i."""
    return Ball(np.stack([-a.x[..., 1, :], a.x[..., 0, :]], axis=-2),
                a.r[..., ::-1, :])


def zero(shape):
    a = np.zeros(shape)
    v = Ball(a)
    v.r = np.zeros_like(a)
    return v


def extend(a, shape):
    z = zero(shape)
    ix = tuple(slice(i) for i in a.x.shape)
    z.x[ix], z.r[ix] = a.x, a.r
    return z


def bands(n):
    """Nonzero Legendre coefficients by offset from the wall index."""
    j = np.arange(n)
    s = np.array([isqrt(2*k+2)+1 for k in range(n)])
    t = np.array([isqrt(2*k+4)+1 for k in range(n)])
    a, b = rounded(s/(2*j+3)), rounded(t/(2*j+5))
    c, e = rounded(t/((2*j+5)*(2*j+3))), rounded(t/((2*j+5)*(2*j+7)))
    d = [(0, -a), (2, a)]
    pol = [(0, c), (2, -c-e), (4, e)]
    der = [(1, -b), (3, b)]
    return [(d, [(1, Ball(s))]), (pol, der), (der, [(2, Ball(t))])]


def expand(a, terms):
    v = zero((*a.x.shape[:-1], a.x.shape[-1]+4))
    for k, f in terms:
        j = slice(k, k+a.x.shape[-1])
        u = v[..., j]+a*f
        v.x[..., j], v.r[..., j] = u.x, u.r
    return v


def test(a, terms):
    n = a.x.shape[-1]-4
    return sum(a[..., k:k+n]*f for k, f in terms)


def frequency(kappa, ratio):
    """Integer reference cells or a ball for the common frequency multiplier."""
    if isinstance(kappa, Ball):
        check(kappa.x.ndim == 0 and 12 < kappa.x < 14 and
              0 <= kappa.r < 1.e-9, 'variable frequency')
        return kappa*rounded(ratio)
    check(type(kappa) is int and kappa in (13, 15), 'cell wavenumbers')
    return kappa*rounded(ratio)


def frequency_squared(kappa, index):
    if isinstance(kappa, Ball):
        return frequency(kappa, index/400)*kappa
    return rounded(kappa**2*index/400)


class Polar:
    """Frequency factors for nonnegative pairs (m,n)."""
    def __init__(self, m, n, kappa=13):
        # Horizontal wavenumbers (kappa/20, kappa/10).
        variable = isinstance(kappa, Ball)
        check(variable or (type(kappa) is int and kappa in (13, 15)), 'cell wavenumbers')
        self.kappa = kappa
        i = np.arange(m+1)[:, None, None, None]
        j = np.arange(n+1)[None, :, None, None]
        r = np.maximum(np.maximum(i, 2*j), 1)
        self.mu = (1.+(i > 0))*(1.+(j > 0))
        if variable:
            self.p, self.q = frequency(kappa, i/20), frequency(kappa, j/10)
        else:
            self.p, self.q = rounded(kappa*i/20), rounded(kappa*j/10)
        self.k2 = frequency_squared(kappa, i*i+4*j*j)
        t = ((j != 0) | (i == 0) | (i % 2 == 1))
        pol = ((j != 0) | ((i > 0) & (i % 2 == 0)))
        self.tx = rounded(np.where(i+j == 0, 1., 2*j/r)*t)
        self.tz = rounded(-i/r*t)
        self.px = rounded(i/r*pol)
        self.pz = rounded(2*j/r*pol)
        if variable:
            self.py = frequency(kappa, (i*i+4*j*j)/(20*r)*pol)
        else:
            self.py = rounded(kappa*(i*i+4*j*j)/(20*r)*pol)

    def velocity(self, a, grad=False):
        n = a.x.shape[-1]
        b = bands(n)
        tor = expand(a[:, ::2], b[0][int(grad)])
        c = a[:, np.maximum(0, 2*np.arange(tor.x.shape[1])-1)]
        pol = expand(c, b[1][int(grad)])
        der = expand(c, b[2][int(grad)])
        u = self.tx*tor+self.px*der
        return stack([join([u[:1], ip(u[1:])]), self.py*pol,
                      ip(self.tz*tor+self.pz*der)])

    def project(self, f, g):
        """Pair f with shapes, g with their wall derivatives."""
        b = bands(f.x.shape[-1])
        shape = (*f.x.shape[:-1], f.x.shape[-1]+4)
        def part(u, j):
            x = join([u[0, :1], -ip(u[0, 1:])])
            z = -ip(u[2])
            t = self.tx*x+self.tz*z
            d = self.px*x+self.pz*z
            pol = self.py*u[1]
            return (test(extend(t, shape[1:]), b[0][j]),
                    test(extend(d, shape[1:]), b[2][j])+test(extend(pol, shape[1:]), b[1][j]))
        a, h = part(f, 0)
        c, k = part(g, 1)
        return stack([a+c, h+k])


def ymul(a):
    """Multiply by wall coordinate y in a Legendre expansion."""
    z = zero(a.x.shape)
    n = a.x.shape[-1]
    j = np.arange(n-1)
    x = a[..., :-1]*rounded((j+1)/(2*j+1))
    z.x[..., 1:], z.r[..., 1:] = x.x, x.r
    y = z[..., :-1]+a[..., 1:]*rounded((j+1)/(2*j+3))
    z.x[..., :-1], z.r[..., :-1] = y.x, y.r
    return z


def rms(a, weight):
    """Upper bound for a real weighted sum of squares, followed by square root."""
    check(a.size <= 10**8, 'sum length')
    return float(inflate(np.sqrt(inflate(np.sum(weight*(a*a)), a.size))))


def nonlinear(u, p, K, vmax, engine=None):
    product = engine.flux if engine is not None else flux
    evaluate = engine.transform if engine is not None else transform
    V, weights = gauss(K)
    a = evaluate(u, V[:u.x.shape[-1]])
    measure = weights.upper()*p.mu
    energy, err = rms(a.x, measure), rms(a.r, measure)
    small = float(np.min(weights.x)*.5)
    check(small > 0 and np.all(weights.x > small+weights.r), 'wall weights')
    samples, fft_err, peak = product(a.x, vmax, err, energy, small)
    q = evaluate(Ball(samples), transpose(V*weights))
    # Tensor norms count off-diagonal entries twice. The moment error is
    # measured with inverse Legendre masses, before taking the divergence.
    cover = Polar(q.x.shape[1]-1, q.x.shape[2]-1, p.kappa)
    mult = np.array([1., 2., 2., 1., 2., 1.])[:, None, None, None, None]
    proj = rms(q.r, mult*cover.mu*(2*np.arange(K)+1))
    return q.x, fft_err, proj, peak


def weak(p, u, uy, c, omega, R, q):
    """All weak entries divided by the horizontal orbit multiplicity."""
    U = extend(u, (3, *q.shape[1:]))
    Du = extend(uy, U.x.shape)
    w = rounded(1/(2*np.arange(q.shape[-1])+1))
    f = p.k2*U + p.p*ip(R*ymul(U)-c*U)
    coupling = stack([U[1]*(ball(R)-omega), U[0]*omega, zero(U[0].x.shape)])
    vol = w*(f+coupling)+p.p*ip(Ball(q[[0, 1, 2]]))+p.q*ip(Ball(q[[2, 4, 5]]))
    wall = w*Du-Ball(q[[1, 3, 4]])
    return p.project(vol, wall)


def binary64():
    check(np.finfo(float).eps == 2.**-52 and sys.float_info.rounds == 1 and
          0 < np.float64(2.**-1022)*.5 < 2.**-1022, 'requires binary64 nearest')


def check_wave(a, c, omega=0., R=200., vmax=200., verbose=False):
    """Positive profiles as an array (M+1,2N+1,2,L) of real,imaginary parts."""
    binary64()
    check(a.dtype == np.float64 and np.isfinite(a).all() and a.ndim == 4 and
          a.shape[1] % 2 == 1 and a.shape[2] == 2 and not np.any(a[0, :, 1]),
          'complex profile format')
    m, n, l = a.shape[0]-1, a.shape[1]//2, a.shape[3]
    check(1 <= m <= 128 and 1 <= n <= 128 and 2 <= l <= 200 and
          np.isfinite([c, omega, R, vmax]).all(), 'input range')
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        p, test_p = Polar(m, n), Polar(2*m, 2*n)
        u, uy = (p.velocity(Ball(a), grad) for grad in [False, True])
        q, e, r, peak = nonlinear(u, p, 2*l+7, vmax)
        z = weak(test_p, u, uy, c, omega, R, q)
        bound = rms(z.upper(), test_p.mu)
        total = float(inflate(bound+e+r, 32))
        check(np.isfinite(total), 'invalid residual bound')
        if verbose:
            print('mesh', (m, n, l), 'peak ~', peak, 'weak center, radius ~',
                  rms(z.x, test_p.mu), rms(z.r, test_p.mu))
            print('weak, horizontal and wall errors ~', bound, e, r, 'total ~', total,
                  flush=True)
    return total
