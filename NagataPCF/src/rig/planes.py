"""Two real horizontal transforms in wall slices, with the contraction.

All entries of the matrices are the same enclosed tables as in Horizontal.
The optional symmetry split checks reflected copies of the tables and
enlarges the horizontal and wall arithmetic allowances. The unpaired
order remains available for independent comparisons.
"""

import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .energy import check
from .product import Product


def tables(H):
    """One cosine row table and one sine row table, independent of m."""
    z = np.stack([A.x[0] for A, _ in H.z])
    x = H.x.x
    check(x.shape == (H.nx, 2*H.M+1) and z.shape == (2, H.nz, H.N+1),
          'plane tables')
    for odd, (A, phase) in enumerate(H.z):
        p = (odd+np.arange(H.M+1)) % 2
        check(np.array_equal(p, phase) and np.array_equal(z[p], A.x), 'plane phases')
    return x, z


def reflected(H, transpose=False):
    """Pack one representative from each orbit, preserving exact phases."""
    X, Z = tables(H)
    x, z, m, n = H.nx, H.nz, H.M, H.N
    h, b = x//2, x//4+1
    k = np.arange(2*m+1)
    phase = 2*(((k+1)//2) % 2)+((k > 0) & (k % 2 == 0))
    sets = [np.flatnonzero(phase == g) for g in range(4)]
    # The only possible midpoint discrepancy comes from signs of centers
    # for cos(pi/2). Check the differences before using any reflected row.
    y = np.arange(b)
    mirror = 1-2*(phase % 2)
    half = 1-2*(phase//2)
    err = max(np.max(abs(X[-y]-mirror*X[y])),
              np.max(abs(X[h+y]-half*X[y])),
              np.max(abs(X[h-y]-half*mirror*X[y])))
    err = max(err, np.max(abs(Z[:, ::-1]-Z*
                              (1-2*((np.arange(n+1)+np.arange(2)[:, None, None]) % 2)))))
    check(err < 1.e-20, 'reflection discrepancy')

    def packed(A):
        return (A.T if transpose else A).ravel()
    a = np.concatenate([packed(X[:b, i]) for i in sets])
    c = np.concatenate([packed(Z[j, :(z+1)//2, k::2]) for j in range(2) for k in range(2)])
    check(a.shape == (b*(2*m+1),) and c.shape == (2*((z+1)//2)*(n+1),),
          'reflected table size')
    return a, c


class Planes(Product):
    def __init__(self, workers=4, *, quarters=False):
        super().__init__(workers)
        self.quarters = quarters
        flags = ["-DPCF_QUARTERS"] if quarters else []
        with tempfile.TemporaryDirectory(prefix='pcf-planes-') as tmp:
            target = Path(tmp)/'planes.so'
            kind = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math', '-ffp-contract=on',
                            *flags, '-fPIC', kind, str(Path(__file__).with_name('planes.c')),
                            '-o', str(target)], check=True)
            obj = ct.CDLL(str(target))
            self.planes = obj.planes
            if quarters:
                self.wall = obj.wall
                self.wall.argtypes = [ct.c_int]*5+[ct.c_void_p]*4+[ct.c_int]*2
                self.wall.restype = None
                self.pair = obj.dual_pair
                self.pair.argtypes = [ct.c_int]*4+[ct.c_void_p]*3+[ct.c_int]*2
                self.pair.restype = None
        self.planes.argtypes = [ct.c_int]*10+[ct.c_void_p]*8+[ct.c_int]*2
        self.planes.restype = ct.c_int

    def horizontal(self, d, strain):
        a, b = d.left, d.right
        k, r = d.K, strain.shape[-1]
        x, z = a.nx, a.nz
        m, n, u, v = a.M+1, a.N+1, b.M+1, b.N+1
        check((x, z) == (b.nx, b.nz) and x % 2 == 0 and x <= 200 and z <= 100
              and 1 <= m <= u <= x//2 and 1 <= n <= v <= z
              and 1 <= k <= 150 and 1 <= r <= 256 and 6*u*v*k*r < 2**30,
              'plane dimensions')
        change = getattr(d, 'change', None)
        check(d.base.shape == (3, x, z, k) and
              (change is None or change.shape == (3, x//2, z, k))
              and strain.shape == (m, n, 6, k, 2, r) and int(d.anti) in (0, 1),
              'plane data')
        if self.quarters:
            X, Z = reflected(a)
            Y, T = reflected(b, transpose=True)
            # Each horizontal matrix has at most 200*200 entries.
            # Account for reuse of the representatives of the orbits.
            d.xerr = max(getattr(d, 'xerr', 0.), max(a.error, b.error)+1.e-14)
        else:
            X, Z = tables(a)
            Y, T = tables(b)
            Y, T = Y.T, T.transpose(0, 2, 1)
        out = np.empty((u, v, 3, k, 2, r))
        data = [np.ascontiguousarray(q) if q is not None else None
                for q in (X, Z, Y, T, d.base, change, strain, out)]
        check(all(q is None or q.dtype == float and q.flags.aligned and q.size < 2**30
                  for q in data), 'plane storage')
        plain = getattr(d, 'plain', False)
        check(not plain or (not self.quarters and not d.anti), 'unshifted grid phases')
        symmetry = 2 if plain else int(d.anti)
        args = (m, n, u, v, x, z, k, r, symmetry, int(getattr(d, "spanwise", False)),
                *(q.ctypes.data if q is not None else None for q in data))
        tasks = [self.pool.submit(self.planes, *args, j, self.workers)
                 for j in range(self.workers)]
        check(not any([f.result() for f in tasks]), 'plane allocation')
        return out

    def project(self, d, a):
        """Pair the Gauss nodes in the common wall factors of Note 37."""
        m, n, _, k, _, r = a.shape
        check(self.quarters and 1 <= m <= 97 and 1 <= n <= 97 and
              4 <= k <= 150 and 1 <= r <= 256 and int(d.anti) in (0, 1)
              and a.shape == (m, n, 3, k, 2, r) and a.size < 2**30,
              'wall dimensions')
        u = d.trial
        f = np.stack(u.f, axis=-1)
        check(f.shape == (m, n, 1, 1, 5) and len(u.d) == 3, 'wall factors')
        # The derivative of the poloidal shape reverses its parity.
        t = []
        for i, y in enumerate(u.d):
            phase = 1-2*((np.arange(k)[:, None]+int(i == 2)) % 2)
            check(y.shape == (k, k) and np.max(abs(y-phase*y[:, ::-1])) < 1.e-24,
                  'wall reflection')
            t.extend(y[j::2, :(k+1)//2].ravel() for j in range(2))
        D = np.concatenate(t)
        check(np.max(abs(f)) <= 1024., 'wall factors')
        d.te = max(getattr(d, 'te', 0.), u.error+1.e-15)
        out = np.empty((m, 2, 2*n-1, k, r))
        data = [np.ascontiguousarray(q) for q in (a, f, D, out)]
        check(all(q.dtype == float and q.flags.aligned for q in data), 'wall storage')
        args = (m, n, k, r, int(d.anti), *(q.ctypes.data for q in data))
        jobs = [self.pool.submit(self.wall, *args, j, self.workers)
                for j in range(self.workers)]
        for job in jobs:
            job.result()
        return out

    def dual_pair(self, lower, v):
        """Same two sums as squares(v) and squares(forward(lower, v))."""
        from .roll import inflate
        m, n, k, w = lower.shape
        r = v.shape[-1]
        check(self.quarters and 1 <= m <= 97 and 1 <= n <= 193 and 4 <= k <= 150
              and w == 5 and 1 <= r <= 256 and v.shape == (m, 2, n, k, r)
              and v.size <= 10**8, 'dual pair size')
        y = np.empty((2*m*n, 2))
        data = [np.ascontiguousarray(q) for q in (lower, v, y)]
        check(all(q.dtype == float and q.flags.aligned for q in data), 'dual pair storage')
        args = (m, n, k, r, *(q.ctypes.data for q in data))
        jobs = [self.pool.submit(self.pair, *args, j, self.workers)
                for j in range(self.workers)]
        for job in jobs:
            job.result()
        return tuple(map(float, inflate(np.sum(y, axis=0), v.size)))
