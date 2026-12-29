"""Separable real matrices for the adjoint wave calculation.

Horizontal coefficients are normalized by sqrt(mu_m mu_n), values by
the square root of the grid weight. Half a spanwise grid suffices by
shift-reflection. Wall values also carry sqrt(w). No FFT library enters
the estimates here.
"""

from fractions import Fraction as Q
from functools import lru_cache
from math import factorial
import numpy as np

from .energy import check
from .quadrature import gauss
from .roll import (norm_root, Ball, U, dot, inflate, norm, primitives, rounded, stack,
                   transpose)
from .spatial import Polar, extend, ip, zero


def root(a):
    """Positive square root. The input must be bounded away from zero."""
    x = np.sqrt(a.x)
    check((a.x > 2*a.r).all() and np.isfinite(x).all(), 'square root range')
    return Ball(x, inflate(a.r/x+2*U*x))


@lru_cache(None)
def cosine(n):
    """Enclose cos(k pi/n), k=0,...,2n-1, by the Taylor formula."""
    check(2 <= n <= 512, 'trigonometric length')
    pi = Q('3.141592653589793238462643383279')
    def atan(t):
        return sum(Q((-1)**j, (2*j+1)*t**(2*j+1)) for j in range(25))
    check(abs(16*atan(5)-4*atan(239)-pi)+Q(20, 5**51) < Q(1, 10**29), 'pi')
    values = []
    for i in range(n//2+1):
        x = pi*i/n
        # Horner in x^2, with the next omitted term below 10^-26.
        a = Q(1)
        for k in range(34, 1, -2):
            a = 1-a*x*x/(k*(k-1))
        check(x**36/factorial(36) < Q(1, 10**26), 'cosine remainder')
        values.append(float(a))
    v = np.array([values[i] if 2*i <= n else -values[n-i] for i in range(n+1)])
    return Ball(np.r_[v, v[-2:0:-1]], 2.**-51)


def scale(n):
    return rounded(np.sqrt(1.+(np.arange(n+1) > 0)))


def repeat(a, shape):
    return Ball(a.x.reshape(shape), a.r.reshape(shape))


def row_norm(a):
    """Frobenius norm bound on every matrix in a stack."""
    check(a.shape[-1]*a.shape[-2] <= 10**6, 'stack norm size')
    return float(inflate(norm_root(np.max(np.sum(a*a, axis=(-2, -1)))), 10**6))


def constants(a, name, verbose=False):
    """Largest matrix norm and absolute error per independent block."""
    n = a.x.shape[-1]
    check(n <= 1024, 'matrix length')
    mag = row_norm(a.upper())
    err = float(inflate(row_norm(a.r)+4*n*U*mag, 100))
    check(np.isfinite(mag+err), 'matrix enclosure')
    if verbose:
        print(name, 'norm, error', mag, err, flush=True)
    return mag, err


def rotate(f, phase):
    """Multiply rows of real/imaginary pairs by i^phase."""
    z = np.empty_like(f)
    for k in range(4):
        ix = np.flatnonzero(phase % 4 == k)
        if k % 2:
            z[ix, 0] = (-1 if k == 1 else 1)*f[ix, 1]
            z[ix, 1] = (1 if k == 1 else -1)*f[ix, 0]
        else:
            z[ix] = f[ix] if k == 0 else -f[ix]
    return z


def pack(f):
    """Real rows m=0, Re 1, Im 1, ... ."""
    return f.reshape(-1, *f.shape[2:])[[0, *range(2, 2*len(f))]]


def unpack(f):
    v = np.zeros((len(f)+1, *f.shape[1:]))
    v[0], v[2:] = f[0], f[1:]
    return v.reshape(-1, 2, *v.shape[1:])


class Horizontal:
    def __init__(self, M, N, nx, nz, verbose=False):
        check(nx % 2 == 0 and nx > 2*M and nz > N, 'horizontal grid')
        self.M, self.N, self.nx, self.nz = M, N, nx, nz
        m, x = np.arange(M+1), np.arange(nx)
        i = 2*np.outer(x, m)
        g = cosine(nx)
        A = g[i % (2*nx)]*scale(M)*root(rounded(1/nx))
        B = -g[(i-nx//2) % (2*nx)]*scale(M)*root(rounded(1/nx))
        self.x = zero((nx, 2*M+1))
        for t, a in [(slice(1, None, 2), A[:, 1:]), (slice(2, None, 2), B[:, 1:]),
                     (0, A[:, 0])]:
            self.x.x[:, t], self.x.r[:, t] = a.x, a.r
        j = np.outer(2*np.arange(nz)+1, np.arange(N+1))
        h = cosine(2*nz)
        V = stack([h[j % (4*nz)], h[(j-nz) % (4*nz)]])*scale(N)*root(rounded(1/nz))
        self.z = []
        for odd in (0, 1):
            phase = (m+odd) % 2
            self.z.append((V[phase], phase))
        bounds = [constants(a, 'horizontal', verbose)[1] for b in [self.x, V]
                  for a in (b, transpose(b))]
        self.error = max(bounds)

    def evaluate(self, a, odd, phase):
        """Input shape (M+1,2,N+1,K), with no wall quadrature weights."""
        Z, p = self.z[odd]
        b = Z[:, None] @ a
        def shift(u):
            return pack(rotate(u, p+phase)).reshape(2*self.M+1, -1)
        v = self.x @ Ball(shift(b.x), abs(shift(b.r)))
        return repeat(v, (self.nx, self.nz, a.x.shape[-1]))

    def forward(self, f, odd, phase, mul):
        """Shape (m, n, K, 2, r) to (x, z, K, r) for one component."""
        m, n, k, _, r = f.shape
        Z, p = self.z[odd]
        a = mul(Z.x, f.reshape(m, n, -1)).reshape(m, self.nz, k, 2, r)
        v = rotate(a.transpose(0, 3, 1, 2, 4), p+phase)
        return mul(self.x.x, pack(v).reshape(2*m-1, -1)).reshape(self.nx, self.nz, k, r)

    def reverse(self, f, odd, phase, mul):
        """Transpose of forward, including the phase for the sine sum."""
        _, _, k, r = f.shape
        Z, p = self.z[odd]
        b = mul(self.x.x.T, f.reshape(self.nx, -1))
        a = rotate(unpack(b), -p-phase)
        return mul(Z.x.transpose(0, 2, 1)[:, None], a.reshape(self.M+1, 2, self.nz, k*r)
                   ).reshape(self.M+1, 2, self.N+1, k, r)


def grid(a, c, R, nx, nz, K, kappa=13):
    """Unweighted total velocity relative to the travelling frame."""
    m, n = len(a)-1, a.shape[1]//2
    H = Horizontal(m, n, nx, nz)
    g = Polar(m, n, kappa)
    u = g.velocity(Ball(a))
    P, _ = gauss(K)
    y = P[1]
    v = u @ P[:u.x.shape[-1]]
    b = v*root(Ball(g.mu*nx*nz))
    def sample(i):
        x = b[i]
        z = Ball(x.x.transpose(0, 2, 1, 3), x.r.transpose(0, 2, 1, 3))
        s = H.evaluate(z, int(i == 2), 0)
        return s+R*y-c if not i else s
    return stack([sample(i) for i in range(3)])


def wall(L, K):
    P, w = gauss(K)
    # Only moments of degrees below K occur in the adjoint flux.
    x = P[:L+4]*root(w)
    return [[v[:, :K] @ x for v in rows] for rows in primitives(L)]


def factors(M, N, anti=False, kappa=13):
    p = Polar(M, N, kappa)
    if anti:
        # At n=0 use e_z at m=0, toroidal at positive even m and
        # poloidal at odd m. The phase of the mean is handled separately.
        k = np.arange(M+1)
        odd = k % 2 == 1
        for f, val in [(p.tx, np.zeros_like(k)), (p.tz, (k == 0)*2.-(~odd)),
                       (p.px, odd), (p.py, (kappa*k/20)*odd)]:
            f.x[:, 0, 0, 0] = val
            f.r = f.r.copy()
            f.r[:, 0, 0, 0] = rounded(val).r
    a = scale(N)[None, :, None, None]
    return [f*a for f in (p.tx, p.tz, p.px, p.pz, p.py)]


def strain_table(M, N, L, K, anti=False, kappa=13):
    """Symmetric gradient times two. Use -i times the mean toroidal input."""
    (d, t, e), (dy, _, ey) = [list(map(transpose, b)) for b in wall(L, K)]
    a, b, x, z, y = factors(M, N, anti, kappa)
    g = Polar(M, N, kappa)
    p, q = g.p, g.q
    # Vertical component Y, horizontal components iX,iZ.
    # Return 6 rows. xy,yz still require multiplication by i.
    out = zero((M+1, N+1, 6, K, 2, L))
    def row(i, u, v):
        for j, val in enumerate((u, v)):
            if val is not None:
                out.x[:, :, i, :, j] = val.x
                out.r[:, :, i, :, j] = val.r
    row(0, -2*p*a*d, -2*p*x*e)
    row(1, a*dy, x*ey+p*y*t)
    row(2, -(p*b+q*a)*d, -(p*z+q*x)*e)
    row(3, None, 2*y*e)
    row(4, b*dy, z*ey+q*y*t)
    row(5, -2*q*b*d, -2*q*z*e)
    return repeat(out, (M+1, N+1, 6*K, 2*L))


def trial_table(M, N, K, anti=False, kappa=13):
    """Transpose of trial velocity evaluation, moments cut before degree K."""
    (d, t, e), _ = wall(K, K)
    a, b, x, z, y = factors(M, N, anti, kappa)
    out = zero((M+1, N+1, 2, K, 3, K))
    for i, j, v in [(0, 0, a*d), (0, 2, b*d), (1, 0, x*e), (1, 1, y*t), (1, 2, z*e)]:
        out.x[:, :, i, :, j] = v.x
        out.r[:, :, i, :, j] = v.r
    return repeat(out, (M+1, N+1, 2*K, 3*K))


def speed(a, M, N, K, anti=False, kappa=13):
    """Phase column for a physical speed unit. The row is its negative."""
    m, n = len(a)-1, a.shape[1]//2
    p = Polar(m, n, kappa)
    u = p.velocity(Ball(a))
    k = p.q if anti else p.p
    x = extend(-k*ip(u), (*u.x.shape[:-1], K))
    v = p.project(x*rounded(1/(2*np.arange(K)+1)), zero(x.x.shape))
    v = v*scale(m)[None, :, None, None, None]
    v = v*(1.+(np.arange(n+1) > 0))[None, None, :, None, None]
    def form(h):
        z = np.zeros((M+1, 2, 2*N+1, K))
        z[:m+1, :, :2*n+1:2] = h[0].transpose(0, 2, 1, 3)
        z[:m+1, :, 1:2*n+1:2] = h[1, :, 1:].transpose(0, 2, 1, 3)
        z[:m+1, :, 0] += h[1, :, 0]
        if anti:
            # In m=0,n>0 the basis carries i relative to the fixed space.
            # The zero spanwise frequency has identically zero derivative.
            z[0, 0] = z[0, 1]
            z[0, 1] = 0.
            z[:, :, 0] = 0.
        return z
    return Ball(form(v.x), inflate(form(v.r)+U*abs(form(v.x))))
