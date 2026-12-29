"""Matrix-free Fourier--Legendre equations in either shift-reflection sector.

These are numerical operations. Use gradient-orthonormal real coordinates,
including conjugacy weights, with the velocity polarizations of Note 06.
The weak form is evaluated by differentiating the test in the flux pairing.
"""

import numpy as np
from scipy.fft import irfft2, rfft2, next_fast_len

from .harmonic import Mode


def padded(a, shape):
    z = np.zeros(shape, dtype=a.dtype)
    block = tuple(slice(0, min(i, j)) for i, j in zip(a.shape, shape))
    z[block] = a[block]
    return z


def unpair(f, dtype=float):
    """Flatten m = 0, Re(1), Im(1), ... with n and then j inside."""
    shape = (2*len(f)-1,)+f.shape[1:]
    a = np.empty(shape, dtype)
    a[0] = f[0].real
    a[1::2] = f[1:].real
    a[2::2] = f[1:].imag
    return a.ravel()


def pair(f, dtype=complex):
    a = np.empty(((len(f)+1)//2,)+f.shape[1:], dtype)
    a[0] = f[0]
    a[1:].real = f[1::2]
    a[1:].imag = f[2::2]
    return a


def batch(A, c):
    return (A @ c[..., None])[..., 0]


class Spectral:
    real_type = float
    complex_type = complex

    def __init__(self, M, N, L, workers=1, anti=False, cell=None):
        self.anti = anti
        self.M, self.N, self.L = self.shape = M, N, L
        self.workers = workers
        self.grid = (2*M+1, 2*N+1, L)
        self.coeff = (M+1, 2*N+1, L)
        self.size = int(np.prod(self.grid))
        modes = [Mode(m, N, L, anti=anti, cell=cell) for m in range(M+1)]
        d = modes[0]
        self.y, self.w = d.y, d.w
        self.nx = next_fast_len(3*M+1, real=True)
        self.nz = next_fast_len(3*N+1)
        self.p = np.array([z.p for z in modes])[:, None, None]
        self.q = d.q[None, :, None]
        self.neg = (-1.)**(np.arange(M+1)+anti)
        self.R = np.stack([z.R for z in modes])
        self.Ri = np.stack([z.Ri for z in modes])
        self.sqrt = np.sqrt(np.array([1]+[2]*M))[:, None, None]
        self.raw_scale = np.sqrt(np.stack([z.G.diagonal(axis1=-2, axis2=-1)
                                           for z in modes]))*self.sqrt
        self.mu = d.mult[None, :, None]
        self.pol = d.block[1]
        self.tor = d.block[0]
        self.n0p = np.array([z.poloidal for z in modes])
        self.vectors = np.stack([z.vectors for z in modes], axis=1)
        self.basis = np.stack(d.val+d.dy)
        self.tests = self.basis*self.w[None, :, None]
        # Complex vector multipliers for the 3 scalar shapes in a velocity.
        self.tx, self.tz = self.vectors[0, :, :, [0, 2], None]
        self.py = self.vectors[1, :, :, 1, None]
        self.px, self.pz = self.vectors[2, :, :, [0, 2], None]
        self.rhs = None

    def raw(self, x):
        """Energy coordinates to positive Fourier coefficients."""
        return batch(self.Ri, pair(x.reshape(self.grid), self.complex_type))/self.sqrt

    def white(self, a):
        """Positive Fourier coefficients to real energy coordinates."""
        return unpair(batch(self.R, a)*self.sqrt)

    def dual(self, a):
        """Unweighted weak profile coefficients to real energy-dual coordinates."""
        return unpair(batch(self.Ri.swapaxes(-1, -2), a)*self.sqrt, self.real_type)

    def restrict(self, x, shape):
        return padded(x.reshape(self.grid), shape).ravel()

    def lift(self, u, old):
        return padded(u.reshape(old.grid), self.grid).ravel()

    def old_map(self):
        """Return indices and weights taking old unit-column coordinates to raw."""
        if self.anti:
            raise ValueError('old coordinates are for the fixed space only')
        j, sign = [], []
        for m in range(self.M+1):
            for n in range(self.N+1):
                for b in ([0] if not n else [2*n-1, 2*n]):
                    tor = not b % 2 and (n or not self.n0p[m])
                    # Old toroidal columns at m>0 do not include the phase i.
                    if not m:
                        j.append((0, b))
                        sign.append(1.)
                    elif tor:
                        j.extend([(2*m, b), (2*m-1, b)])
                        sign.extend([-1., 1.])
                    else:
                        j.extend([(2*m-1, b), (2*m, b)])
                        sign.extend([1., 1.])
        a, b = np.array(j).T
        k = (a*(2*self.N+1)+b)
        scale = self.raw_scale[(a+1)//2, b]*np.array(sign)[:, None]
        return k, scale

    def from_old(self, x):
        k, scale = self.old_map()
        u = np.zeros_like(scale)
        u[k] = x.reshape(-1, self.L)/scale
        return self.white(pair(u.reshape(self.grid)))

    def to_old(self, x):
        k, scale = self.old_map()
        return (unpair(self.raw(x)).reshape(-1, self.L)[k]*scale).ravel()

    def dx(self, x):
        u = x.reshape(self.grid)
        z = np.zeros_like(u)
        z[1::2] = -self.p[1:]*u[2::2]
        z[2::2] = self.p[1:]*u[1::2]
        return z.ravel()

    def profiles(self, a, derivative=False):
        """Positive Fourier velocity profiles on the wall quadrature grid."""
        d, t, dt = self.basis[3:] if derivative else self.basis[:3]
        tor = a[:, self.tor] @ d.T
        pol = a[:, self.pol]
        dp = pol @ dt.T
        return (self.tx*tor+self.px*dp, self.py*(pol @ t.T),
                self.tz*tor+self.pz*dp)

    def values(self, u):
        """Real grid of the velocity, order (component, y, z, x)."""
        a = np.zeros((3, len(self.y), self.nz, self.M+1), self.complex_type)
        for j, b in enumerate(u):
            a[j, :, :self.N+1] = b.transpose(2, 1, 0)
            if self.N:
                a[j, :, -self.N:] = ((-1 if j == 2 else 1)*self.neg
                                      *a[j, :, self.N:0:-1])
        return irfft2(a, s=(self.nz, self.nx), norm='forward', workers=self.workers,
                      overwrite_x=True)

    def fourier(self, a):
        v = rfft2(a, norm='forward', workers=self.workers, overwrite_x=True)
        return v[:, :self.N+1, :self.M+1].transpose(2, 1, 0).copy()

    def fields(self, x):
        u = self.profiles(self.raw(x))
        return u, self.values(u)

    def project(self, f, df=None):
        """Weak coefficients of f paired with the test and df with its y derivative."""
        def term(a, j):
            d, t, dt = self.tests[j:j+3]
            tor = (self.tx.conj()*a[0]+self.tz.conj()*a[2]) @ d
            pol = (self.px.conj()*a[0]+self.pz.conj()*a[2]) @ dt + self.py.conj()*(a[1] @ t)
            return tor, pol
        tor, pol = term(f, 0)
        if df is not None:
            td, pd = term(df, 3)
            tor += td
            pol += pd
        y = np.empty(self.coeff, self.complex_type)
        y[:, ::2] = tor*self.mu
        y[:, 1::2] = pol[:, 1:]*2.
        y[:, 0] += pol[:, 0]
        return self.dual(y)

    def div(self, U, u, omega, V=None):
        """Divergence of U x U or U x V + V x U, with rotation on profile u."""
        def tensor(i, j):
            if V is None:
                a = U[i]*U[j]
            elif i == j:
                a = 2*U[i]*V[j]
            else:
                a = U[i]*V[j]+U[j]*V[i]
            return self.fourier(a)
        xx, xy, xz, yy, yz, zz = [tensor(i, j) for i in range(3) for j in range(i, 3)]
        p, q = 1j*self.p, 1j*self.q
        f = (p*xx+q*xz-omega*u[1], p*xy+q*yz+omega*u[0], p*xz+q*zz)
        return self.project(f, (-xy, -yy, -yz))

    def state(self, x, c, omega=0., R=200.):
        """Return the residual, Jacobian action and two physical parameter columns."""
        if self.anti:
            raise ValueError('the base velocity must be shift-reflection invariant')
        u, U = self.fields(x)
        U[0] += (R*self.y-c)[:, None, None]
        f = x+self.div(U, u, omega)
        def action(v):
            h, V = self.fields(v)
            return v+self.div(U, h, omega, V)
        dc = self.project([-1j*self.p*z for z in u])
        do = self.project((-u[1], u[0], 0.))
        return f, action, dc, do

    def diagnostics(self, x, R=200.):
        """Transport, flux, even mean norm, nonzero x modes in L2 and H1."""
        u, v, w = self.profiles(self.raw(x))
        mean = u[0, 0].real
        mu = self.mu*self.sqrt**2
        uv = (mu*(u.conj()*v).real).sum(axis=(0, 1))
        kinetic = (mu*(abs(u)**2+abs(v)**2+abs(w)**2))[1:].sum(axis=(0, 1))
        return np.array([-R+self.w@uv, 2*self.w@mean,
                         np.sqrt(self.w@((mean+mean[::-1])/2)**2),
                         np.sqrt(self.w@kinetic), np.linalg.norm(x.reshape(self.grid)[1:])])
