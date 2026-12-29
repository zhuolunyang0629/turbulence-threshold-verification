"""Radix-two horizontal products for the weak residual.

Forward to values uses decimation in frequency. Inverse to coefficients
undoes the bit reversal. Norms in the proof are RMS on values and Euclidean
on coefficients. See Note 08 for the lumped roundoff estimates.
"""

from functools import lru_cache
import numpy as np

from .energy import check
from .strain import cosines
from .roll import norm_root, U, inflate


@lru_cache(None)
def roots(n):
    check(n >= 2 and not n & (n-1), 'radix')
    if n == 2:
        return np.ones(1, complex)
    t = cosines(n//2)
    k = np.arange(n//2)
    return t.x[k]+1j*t.x[(k-n//4) % n]


def transform(a, inverse=False):
    """Positive exponential to values. Modify a contiguous last axis."""
    n = a.shape[-1]
    check(n and not n & (n-1) and a.flags.c_contiguous and a.dtype == complex,
          'horizontal transform')
    steps = range(1, n.bit_length())
    for j in steps if inverse else reversed(steps):
        k = 1 << (j-1)
        x = a.reshape(-1, 2*k)
        l, r = x[:, :k], x[:, k:]
        w = roots(2*k)
        if inverse:
            h = r*w.conj()
            r[:] = l-h
            l += h
        else:
            h = l-r
            l += r
            r[:] = h*w
    if inverse:
        a *= 1./n
    return a


def planes(a, inverse=False):
    z = transform(a, inverse)
    return transform(z.swapaxes(-2, -1).copy(), inverse).swapaxes(-2, -1)


def power(n):
    return 1 << (n-1).bit_length()


def expand(a, size, anti=False):
    """(component, m, n, real/imag, node) to signed complex Fourier grid."""
    _, m, n, _, y = a.shape
    c = np.zeros((3, y, *size), complex)
    c[:, :, :m, :n] = (a[..., 0, :]+1j*a[..., 1, :]).transpose(0, 3, 1, 2)
    sign = np.array([1., 1., -1.])[:, None, None, None]*(-1.)**(np.arange(m)[:, None]+anti)
    if n > 1:
        c[:, :, :m, -n+1:] = sign*c[:, :, :m, n-1:0:-1]
    if m > 1:
        minus = c[:, :, m-1:0:-1]
        c[:, :, -m+1:] = minus[:, :, :, -np.arange(size[1])].conj()
    return c


PAIRS = [(i, j) for i in range(3) for j in range(i, 3)]


def flux(a, vmax, error, energy, weight, chunk=8):
    """Return positive Fourier coefficients of the six products at all nodes.

    The exact nodal velocity differs from the center by RMS <= error.
    Energy bounds its center RMS. Weight bounds the smallest wall weight
    from below. The product error is a single bound in tensor RMS norm.
    """
    _, m, n, _, y = a.shape
    shape = power(4*m-3), power(4*n-3)
    q = np.empty((6, 2*m-1, 2*n-1, 2, y))
    peak = 0.
    for first in range(0, y, chunk):
        part = slice(first, first+chunk)
        h = planes(expand(a[..., part], shape)).real.copy()
        local = float(np.max(np.sum(h*h, axis=0)))
        check(np.isfinite(local), 'nonfinite nodal velocity')
        peak = max(peak, local)
        for t, (i, j) in enumerate(PAIRS):
            z = planes((h[i]*h[j]).astype(complex), inverse=True)
            # Project onto both symmetries before restricting to positive
            # modes. A simple restriction could amplify errors by two.
            b = np.arange(2*m-1)[:, None]
            k = np.arange(2*n-1)[None, :]
            sign = (-1.)**(b+int(i == 2)+int(j == 2))
            up = ((z[:, b, k]+z[:, -b, -k].conj())+
                  sign*(z[:, b, -k]+z[:, -b, k].conj()))*.25
            up = up.transpose(1, 2, 0)
            q[t, :, :, 0, part] = up.real
            q[t, :, :, 1, part] = up.imag
    return flux_bound(q, shape, peak, vmax, error, energy, weight)


def flux_bound(q, shape, peak, vmax, error, energy, weight):
    levels = sum(v.bit_length()-1 for v in shape)
    check(0 < levels <= 32 and 0 < weight <= 1. and
          0 <= vmax and 0 <= error and 0 <= energy, 'invalid input sizes')
    peak = float(inflate(norm_root(peak), 64))
    # gamma bounds the operator error for either transform.
    gamma = 16*(levels+1)*U
    dv = error+gamma*energy
    linfty = peak+np.sqrt(np.prod(shape)/weight)*dv
    check(linfty < vmax, 'nodal maximum velocity')
    total = dv*(linfty+peak)+(gamma+16*U)*peak*(energy+dv)
    return q, float(inflate(total, 4096)), peak
