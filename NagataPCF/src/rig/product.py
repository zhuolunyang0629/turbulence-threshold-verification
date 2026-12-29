"""Optional native implementation of explicit, real binary64 dot products."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .energy import check
from .roll import dot


def offsets(shape, groups):
    num = int(np.prod(shape[:-2]))
    where = np.arange(num, dtype=np.int64).reshape(shape[:-2])
    return np.ascontiguousarray(np.broadcast_to(where, groups).ravel()*int(np.prod(shape[-2:])))


class Product:
    """Callable with the broadcasting convention of numpy.matmul."""

    def __init__(self, workers=4):
        check(1 <= workers <= 32, 'product workers')
        self.workers = workers
        self.pool = ThreadPoolExecutor(workers)
        with tempfile.TemporaryDirectory(prefix='nagata-product-') as path:
            output = Path(path)/'product.so'
            kind = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            subprocess.run(['cc', '-std=c11', '-O3', '-fno-fast-math', '-ffp-contract=on',
                            '-fPIC', kind, str(Path(__file__).with_name('product.c')),
                            '-o', str(output)], check=True)
            self.lib = ct.CDLL(str(output))
        self.fn = self.lib.product
        self.fn.argtypes = [ct.c_int]*4+[ct.c_void_p]*5+[ct.c_int]*2
        self.fn.restype = None
        self.tri = self.lib.forward
        self.tri.argtypes = [ct.c_int]*4+[ct.c_void_p]*3+[ct.c_int]*2
        self.tri.restype = None

    def __call__(self, x, y):
        a, b = np.ascontiguousarray(x), np.ascontiguousarray(y)
        m, l = a.shape[-2:]
        p, n = b.shape[-2:]
        check(a.dtype == b.dtype == float and l == p, 'product input')
        dims = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        g = int(np.prod(dims))
        if g*m*l*n < 200000:
            return dot(a, b)
        # Long scalar border products use the same 4*l*U allowance as
        # the adjoint checks, which separately enforce l <= 10**6.
        check(max(m*l, l*n, m*n, g*m*n) < 2**30 and l <= 10**6, 'product size')
        z = np.zeros((*dims, m, n))
        ia, ib = offsets(a.shape, dims), offsets(b.shape, dims)
        args = (m, l, n, g, ia.ctypes.data, ib.ctypes.data, a.ctypes.data,
                b.ctypes.data, z.ctypes.data)
        futures = [self.pool.submit(self.fn, *args, i, self.workers)
                   for i in range(self.workers)]
        for future in futures:
            future.result()
        return z

    def forward(self, lower, value):
        """Substitution in positive triangular systems of half-bandwidth four."""
        a = np.ascontiguousarray(lower)
        v = np.ascontiguousarray(value)
        m, n, k, w = a.shape
        r = v.shape[-1]
        check(a.dtype == v.dtype == float and w == 5 and v.shape == (m, 2, n, k, r)
              and min(m, n, k, r) >= 1 and max(a.size, v.size) < 2**30, 'banded solve')
        y = np.empty_like(v)
        args = (m, n, k, r, a.ctypes.data, v.ctypes.data, y.ctypes.data)
        futures = [self.pool.submit(self.tri, *args, i, self.workers)
                   for i in range(self.workers)]
        for future in futures:
            future.result()
        return y

    def close(self):
        self.pool.shutdown()
