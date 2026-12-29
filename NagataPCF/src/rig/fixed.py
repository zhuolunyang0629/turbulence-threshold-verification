"""Integer arithmetic for an independent check of three-dimensional fluxes.

The unit for the signed words is 2^-100. All matrix and Fourier products
truncate toward zero in fixed.c. There is no dependence on floating-point
rounding in these comparisons. Fourier coefficients are ordinary complex
pairs and a minus-sector field may be used in either argument.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt, prod
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .energy import check
from .quadrature import leg, refine


BITS = 100
UNIT = 2**BITS
WORD = np.dtype('V16')


def pack(a):
    """Convert a tensor of Python integers to native words."""
    a = np.asarray(a, dtype=object)
    z = np.empty(a.shape, dtype=WORD)
    p = z.view('<u8').reshape(*a.shape, 2)
    p[..., 0] = a % 2**64
    p[..., 1].view('<i8')[...] = a >> 64
    return z


def unpack(a):
    check(a.dtype == WORD, 'word type')
    b = np.ascontiguousarray(a).view('<u8').reshape(*a.shape, 2)
    return (b[..., 1].view('<i8').astype(object) << 64)+b[..., 0].astype(object)


@lru_cache(None)
def cosine(n, k):
    """Interval of width a few units of 2^-160, by repeated bisection of angles."""
    s = 2**160
    check(n >= 2 and not n & (n-1) and 0 <= k < n, 'angle')
    if k == 0:
        return s, s
    if 2*k == n:
        return -s, -s
    if 4*k in (n, 3*n):
        return 0, 0
    a, b = cosine(n//2, k % (n//2))
    x, y = isqrt((s+a)*s//2), 1+isqrt((s+b)*s//2)
    return (-y, -x) if n < 4*k < 3*n else (x, y)


@lru_cache(None)
def roots(n):
    """Positive powers of the first root, with error <= 2 units in modulus."""
    def value(k):
        a, b = cosine(n, k % n)
        r = 2**(160-BITS)
        d = (a+b+r)//(2*r)
        check(max(abs(a-r*d), abs(b-r*d)) <= r, 'twiddle accuracy')
        return d
    return pack([[value(k), value(k-n//4)] for k in range(n//2)])


@lru_cache(None)
def gauss(n):
    """P at Gauss nodes, and normalized weights times P, in integer units."""
    check(2 <= n <= 512, 'quadrature order')
    table = np.empty((n, n), dtype=object)
    weights = []
    s = 2**144
    prev = -s
    for i, t in enumerate(np.polynomial.legendre.leggauss(n)[0]):
        x = refine(t, n)
        a, b = x-2, x+2
        check(prev < a < b < s, 'root brackets')
        prev = b
        v = leg(a, s, n)
        check(v[n]*leg(b, s, n)[n] < 0, 'root sign')
        err = Q(4*n*n, s)
        check(err*UNIT < 1, 'table accuracy')
        for k in range(n):
            table[k, i] = (v[k]*UNIT) >> (145*k)
        z = abs(Q(v[n-1], (2*s)**(n-1)))
        check(z > err, 'weight denominator')
        low = (1-Q(max(abs(a), abs(b)), s)**2)/(n*(z+err))**2
        high = (1-Q(max(0, a, -b), s)**2)/(n*(z-err))**2
        w = int(low*UNIT)
        check(0 < w <= UNIT and high*UNIT-w <= 2, 'weight accuracy')
        weights.append(w)
    check(np.max(abs(table)) <= UNIT, 'Legendre maximum')
    # 2 units from P, 2 units from w, one from the final shift.
    wt = (table*np.array(weights, dtype=object)) >> BITS
    return pack(table), pack(wt.T)


def address(a):
    check(a.dtype == WORD and a.flags.c_contiguous and a.ctypes.data % 16 == 0,
          'unaligned fixed array')
    return a.ctypes.data


class Fixed:
    def __init__(self, workers=2):
        check(1 <= workers <= 32 and sys.byteorder == 'little', 'fixed configuration')
        self.workers = workers
        with tempfile.TemporaryDirectory(prefix='pcf-fixed-') as path:
            target = Path(path)/'fixed.so'
            kind = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            subprocess.run(['cc', '-std=c11', '-O3', '-fPIC', kind,
                            str(Path(__file__).with_name('fixed.c')), '-o', str(target)],
                           check=True)
            self.lib = ct.CDLL(str(target))
        I, P = ct.c_int, ct.c_void_p
        self.lib.fixed_mm.argtypes = [I]*3+[P]*3+[I, I]
        self.lib.fixed_flux.argtypes = [I]*5+[P, P, I, P, I, P, I, I]
        self.pool = ThreadPoolExecutor(workers)

    def run(self, fn, *args):
        jobs = [self.pool.submit(fn, *args, i, self.workers) for i in range(self.workers)]
        values = [a.result() for a in jobs]
        check(all(v == 0 for v in values), 'fixed overflow or allocation')

    def product(self, a, b):
        k, m = a.shape[-1], prod(a.shape[:-1])
        l, n = b.shape
        check(k == l and 1 <= k <= 512 and 1 <= n <= 512 and 0 < m < 2**28,
              'fixed product shape')
        y = np.empty((*a.shape[:-1], n), dtype=WORD)
        self.run(self.lib.fixed_mm, m, k, n, address(a), address(b), address(y))
        return y

    def tensor(self, a, left_odd, b, right_odd, nx, nz):
        f, h, j, d, k = a.shape
        m, n = h-1, j-1
        check(f == 3 and d == 2 and 0 < m <= 128 and 0 < n <= 128 and
              0 < k <= 512 and 4*m < nx <= 1024 and 4*n < nz <= 1024 and
              not (nx & (nx-1) or nz & (nz-1)) and
              left_odd in (False, True) and right_odd in (False, True) and
              (b is None or a.shape == b.shape), 'fixed tensor shape')
        w = roots(max(nx, nz))
        y = np.empty((6, 2*m+1, 2*n+1, 2, k), dtype=WORD)
        plain = getattr(self, 'plain', False)
        check(not plain or not (left_odd or right_odd), 'unshifted reflection')
        self.run(self.lib.fixed_flux, m, n, k, nx, nz, address(w), address(a),
                 2 if plain else int(left_odd), None if b is None else address(b),
                 2 if plain else int(right_odd), address(y))
        return y

    def close(self):
        self.pool.shutdown()


def loss(shape, A, B, terms):
    """RMS error in the tensor in physical units, including the wall moments."""
    m, n, l = shape
    k = 2*l+7
    levels = (4*m).bit_length()+(4*n).bit_length()
    size = 2**levels
    check(terms in (1, 2) and min(A, B) >= 0, 'tensor size bounds')
    def error(a):
        return size*(4*(l+4)+6*a+6)
    c = terms*A*B
    z = terms*(B*error(A)+(A+1)*error(B)+1)+levels*(2*c+8)
    check(max(error(A), error(B), z) < UNIT, 'fixed error exceeds one')
    # First charge the horizontal error in sample norm, then the
    # wall multiplication error with the inverse Legendre masses.
    count = (4*m+1)*(4*n+1)
    horizontal = 3*(isqrt(count)+1)*z
    wall = 3*(isqrt(2*count)+1)*k**2*(5*(c+1)+1)
    return Q(horizontal+wall, UNIT)


def moments(native, u, v=None):
    """All upper triangular flux moments, and the error in physical units.

    A velocity provides the exact integral-coefficient expansion and a
    denominator. Its quantization is rounded down component by component.
    """
    m, n, l = u.shape
    check(v is None or (v.shape == u.shape and v.kappa == u.kappa),
          'mixed velocity shape or cell')
    k = 2*l+7
    t, w = gauss(k)
    def sample(x):
        coeff, size = x.words()
        return native.product(coeff, t[:l+4]), size
    a, A = sample(u)
    b, B = (None, A) if v is None else sample(v)
    err = loss(u.shape, A, B, 1 if v is None else 2)
    out = native.tensor(a, u.odd, b, False if v is None else v.odd,
                        1 << (4*m).bit_length(), 1 << (4*n).bit_length())
    del a, b
    return native.product(out, w), err
