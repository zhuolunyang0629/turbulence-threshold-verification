"""Energy-space verification for the streamwise-independent subharmonic.

The interval path uses binary64 elementary operations (IEEE nearest, gradual
underflow). No numerical linear solve is trusted. One solve suggests finite
adjoint test vectors. All inequalities use the rounded vectors as given.
Notation and derivation are in notes/04-branch.tex.
"""

from math import comb, isqrt
import numpy as np

U = 2.**-52
TINY = 1.e-280


class Ball:
    """Arrays of midpoints and absolute error bounds. No division by intervals."""
    __array_priority__ = 1000

    def __init__(self, x, r=0.):
        self.x = np.asarray(x, dtype=float)
        self.r = np.broadcast_to(r, self.x.shape)

    def __getitem__(self, key):
        return Ball(self.x[key], self.r[key])

    def __neg__(self):
        return Ball(-self.x, self.r)

    def __add__(self, other):
        b = ball(other)
        x = self.x + b.x
        return Ball(x, inflate(self.r+b.r+U*np.abs(x)))

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-ball(b))

    def __rsub__(self, b):
        return (-self) + b

    def __mul__(self, other):
        b = ball(other)
        x = self.x*b.x
        r = (np.abs(self.x)+self.r)*b.r + self.r*np.abs(b.x)
        return Ball(x, inflate(r+U*np.abs(x)))

    __rmul__ = __mul__

    def __matmul__(self, other):
        b = ball(other)
        n = self.x.shape[-1]
        if n > 10000:
            raise ValueError("dot product too long")
        x = dot(self.x, b.x)
        err = dot(np.abs(self.x)+self.r, b.r) + dot(self.r, np.abs(b.x))
        err += (4*n*U)*dot(np.abs(self.x), np.abs(b.x))
        return Ball(x, inflate(err, n))

    def upper(self):
        return inflate(np.abs(self.x)+self.r)


def dot(a, b):
    # Explicitly accumulate products. No assumptions on BLAS mixed precision.
    if a.ndim > 2 or b.ndim > 2:
        return np.einsum('...ik,...kj->...ij', a, b, optimize=False)
    return np.einsum('ik,kj->ij', a, b, optimize=False)


def inflate(x, n=1):
    return x*(1+32*U*n) + TINY


def norm_root(x):
    """Square root of a norm sum with an absolute allowance *before* the root.

    The caller still inflates for relative errors, including the last addition
    and square root. With at most 10**8 binary64 summands, TINY dominates
    their accumulated absolute underflow errors. An allowance after the root
    alone would miss, for instance, a single entry of magnitude 1e-200.
    """
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ArithmeticError('invalid norm sum')
    return np.sqrt(a + TINY)


def ball(v):
    return v if isinstance(v, Ball) else Ball(v)


def rounded(v):
    """Exact inputs rounded once to nearest (small integer quotients)."""
    x = np.asarray(v, dtype=float)
    return Ball(x, 2*U*np.abs(x))


def stack(items, axis=0):
    return Ball(np.stack([a.x for a in items], axis), np.stack([a.r for a in items], axis))


def join(items, axis=0):
    return Ball(np.concatenate([a.x for a in items], axis), np.concatenate([a.r for a in items], axis))


def transpose(a):
    return Ball(a.x.swapaxes(-1, -2), a.r.swapaxes(-1, -2))


def norm(a):
    v = a.upper().ravel()
    if len(v) > 10**8:
        raise ValueError("too many summands")
    return float(inflate(np.sqrt(inflate(np.sum(v*v), len(v)))))


def primitives(L):
    # Legendre coefficient matrices (row = basis index). Integrals start at -1.
    j = np.arange(L)
    P = np.eye(L+4)
    D = Ball(P[j+1]*np.ceil(np.sqrt(2*j+3))[:, None])
    S = Ball(P[j+2]*np.ceil(np.sqrt(2*j+5))[:, None])
    I = rounded((np.eye(L+4, k=1)-np.eye(L+4, k=-1))/(2*np.arange(L+4)+1)[:, None])
    H = S @ I
    return [D @ I, H @ I, H], [D, H, S]


def fields(coeff, stride=1):
    # n=0 toroidal, then poloidal and toroidal for each positive n.
    N = (len(coeff)-1)//2
    f, dy = primitives(coeff.shape[1])
    p = Ball(np.vstack([np.zeros(coeff.shape[1]), coeff[1::2]]))
    t = Ball(coeff[::2])
    k = rounded(13*stride*np.arange(N+1)[:, None]/10)
    def evaluate(basis):
        return stack([t @ basis[0], k*(p @ basis[1]), p @ basis[2]], 1)
    return evaluate(f), evaluate(dy)


def energy_constants(a, ay, b):
    N = a.x.shape[0]-1
    def linfty(v, parity):
        val = v.upper()
        total = 2*np.sum(val[1::2]) if parity else 2*np.sum(val[2::2])+np.sum(val[0])
        return float(inflate(total, 100000))
    k = rounded(13*np.arange(N+1)[:, None, None]/10)
    def grad(p):
        return norm_root(sum(linfty(z[:, j], p)**2 for z in (ay, a*k) for j in range(3)))
    v2 = sum(linfty(a[:, j], 1)**2 for j in range(3))
    # One third of the gradient energy for odd advection. Use delta=1/4.
    B = int(np.ceil(inflate(abs(b)+grad(0)+grad(1)/2+.75*v2+1, 1000)))
    D = int(np.ceil(inflate(norm(a[:, :2]*rounded(np.sqrt(2/(2*np.arange(a.x.shape[-1])+1))))+1.5, 1000)))
    return B, D


def gaunt(rows, cols, count):
    """Mean of P_i P_j P_k in dy/2. Integers are exact before one division."""
    a = np.zeros((count, rows, cols))
    c = [comb(2*i, i) for i in range(rows+cols+count)]
    for i in range(rows):
        for j in range(cols):
            for k in range(abs(i-j), min(count, i+j+1), 2):
                s = (i+j+k)//2
                a[k, i, j] = c[s-i]*c[s-j]*c[s-k]/((2*s+1)*c[s])
    return rounded(a)


def products(a, ay, L, K, *, spanwise_test=False, spanwise_trial=False):
    """Integrate test, base coefficient and trial by a Legendre triple product."""
    N, _, H = a.x.shape
    g = gaunt(L+4, K+4, H)
    flat = join([a, ay], 1)
    def reshape(u, shape):
        return Ball(u.x.reshape(shape), u.r.reshape(shape))
    moment = reshape(reshape(flat, (-1, H)) @ reshape(g, (H, -1)), (N, 6, L+4, K+4))
    f, _ = primitives(L)
    v, dv = primitives(K)
    # A reflection-negative mean has a free spanwise component.
    # Its scalar wall shape is d. Only slot 2 of the cross-flow pair
    # contributes when the corresponding horizontal frequency is zero.
    if spanwise_test:
        f[2] = f[0]
    if spanwise_trial:
        v[2], dv[2] = v[0], dv[0]
    # Advective part B d_y h - p C h, deformation F d_y U - k G U.
    out = {}
    for i in range(3):
        for j in range(3):
            for h in set(([1, 2] if i == j else []) +
                         ([3+i] if j == 1 else []) + ([i] if j == 2 else [])):
                out[i, j, h] = (f[i] @ moment[:, h]) @ transpose(v[j])
        out[i, 'dy'] = (f[i] @ moment[:, 1]) @ transpose(dv[i])
    return out


def convection(products, n, m, stride=1):
    """Unweighted real weak derivative from signed trial m to test n >= 0.

    Apply only when |n-m| is in the base. Pair multipliers 1 or 2 are
    handled by the caller. Both components of the streamfunction trial
    change with m. Its wall-normal component is even, its third is odd.
    """
    h = abs(n-m)
    p = rounded(13*stride*m/10)
    k = rounded(13*stride*(n-m)/10)
    q = rounded(13*stride*n/10)
    sign = 1 if n >= m else -1
    J = products
    def entry(i, j):
        value = Ball(0.)
        if i == j:
            value = J[i, 'dy'][h] - sign*p*J[i, i, 2][h]
        if j == 1:
            value = value + J[i, j, 3+i][h]*(sign if i == 2 else 1)
        if j == 2:
            value = value - k*J[i, j, i][h]*(sign if i == 2 else 1)
        return value
    s = 1 if m >= 0 else -1
    f = p*s
    TT = entry(0, 0)
    TP = f*entry(0, 1) + s*entry(0, 2)
    PP = q*(f*entry(1, 1)+s*entry(1, 2)) + f*entry(2, 1)+s*entry(2, 2)
    return join([join([PP, TP], 0), join([Ball(np.zeros_like(TT.x)), TT], 0)], 1)


def blocks(L, K):
    f, df = primitives(L)
    h, dh = primitives(K)
    def inner(a, c):
        length = min(K, L)+4
        return (a[:, :length]*rounded(1/(2*np.arange(length)+1))) @ transpose(c[:, :length])
    m = [inner(a, c) for a, c in zip(f, h)]
    r = [inner(a, c) for a, c in zip(df, dh)]
    C, D = inner(f[0], h[1]), inner(f[1], h[0])
    zero = Ball(np.zeros((L, K)))
    def mat(n):
        q = rounded(13*n/10)
        a = [x+q*q*y for x, y in zip(r, m)]
        A = join([join([a[1]*q*q+a[2], zero]), join([zero, a[0]])], 1)
        B = -q*join([join([zero, C]), join([D, zero])], 1)
        return A, B
    return mat


def span(n, L):
    return slice(max(0, 2*n-1)*L, (2*n+1)*L)


def system(coeff, b, a, ay, N0, L0, primal, slope=None):
    """Residual vector or rectangular derivative (low tests, full trials)."""
    N, L = (len(coeff)-1)//2, coeff.shape[1]
    # Products have degree <= sum of the two input lengths plus six.
    # The test polynomials start at P_j. Include also diffusion bandwidth 4.
    wide_n, wide_l = N+N0, L+L0+7
    if primal:
        nr, lr, nc, lc = wide_n, wide_l, N, L
    else:
        nr, lr, nc, lc = N0, L0, wide_n, wide_l
    J = products(a, ay, lr, lc)
    linear = blocks(lr, lc)
    size = (2*nr+1)*lr+1
    out = Ball(np.zeros((size, 2 if primal else (2*nc+1)*lc+1)))
    out.r = np.zeros_like(out.x)
    x = Ball(coeff.reshape(-1, 1))
    y = x if slope is None else Ball(slope[:-1, None])
    for n in range(nr+1):
        I = span(n, lr)
        factor = 2 if n else 1
        if primal:
            f = source = Ball(np.zeros((I.stop-I.start, 1)))
        for m in range(max(-nc, n-N), min(n+N, nc)+1):
            omitted = n % 2 == 0 and m % 2 != 0
            if omitted and not primal:
                continue
            H = span(abs(m), lc)
            A = convection(J, n, m)[(0 if n else lr):, (0 if m else lc):]
            if primal:
                if omitted:
                    source = source + (A*.5) @ x[H]
                else:
                    f = f + (A*(.5 if slope is None else 1.)) @ y[H]
            else:
                value = out[I, H] + factor*A
                out.x[I, H], out.r[I, H] = value.x, value.r
        if n <= nc:
            H = span(n, lc)
            sl = (slice(None), slice(None)) if n else (slice(lr, None), slice(lc, None))
            A, B = (v[sl] for v in linear(n))
            if primal:
                f = f + (A+b*B) @ y[H]
                if slope is not None:
                    f = f + slope[-1]*(B @ x[H])
            else:
                value = out[I, H] + factor*(A+b*B)
                out.x[I, H], out.r[I, H] = value.x, value.r
                if n <= N:
                    part = x[span(n, L)]
                    col = factor*B[:, :L] if n == 0 else factor*join([B[:, :L], B[:, lc:lc+L]], 1)
                    col = col @ part
                    out.x[I, -1:], out.r[I, -1:] = col.x, col.r
        if primal:
            pair = join([f, source], 1)
            out.x[I], out.r[I] = factor*pair.x, factor*pair.r
    if primal:
        out.x[-1, 0] = coeff[2, 0]-1 if slope is None else slope[2*L]
    else:
        out.x[-1, 2*lc] = 1
    return out, wide_n, wide_l


def observations(B, D, limit, L):
    # Round the weights up to dyadics by integer square roots.
    f, _ = primitives(L)
    rows = []
    width = (2*limit+1)*L+1
    for n in range(limit+1):
        for j in range(L+4):
            deficit = 1200*B-5*((13*n)**2 + 100*j*(j+1))
            if deficit <= 0:
                break
            for i in range(3 if n else 1):
                start = 2*n*L if i == 0 else (2*n-1)*L
                # weight times the ordinary (unnormalized) Legendre coefficient
                # sqrt(deficit*mu/(1200*(2j+1))) rounded up to a dyadic number
                w = (isqrt((deficit*(2 if n else 1)*2**24)//(1200*(2*j+1)))+1)/4096
                v = w*f[i][:, j]
                if i == 1:
                    v = v*rounded(13*n/10)
                rows.append((start, v))
    if 5*min((13*(limit+1))**2, 100*L*(L+1)) < 1200*B:
        raise ValueError("insufficient observations")
    w = Ball(np.zeros((len(rows)+1, width)))
    w.r = np.zeros_like(w.x)
    for k, (start, v) in enumerate(rows):
        w.x[k, start:start+L], w.r[k, start:start+L] = v.x, v.r
    w.x[-1, -1] = (isqrt(D*D+1)+1)/2
    return w


def mask(n, L, cutoff=None, parent=False):
    modes = (np.arange(2*n+1)+1)//2
    ok = np.ones_like(modes, bool) if not parent else modes % 2 == 0
    j = np.arange(L)
    return np.r_[(ok[:, None] & (j < (cutoff or L))).ravel(), not parent]


def adjoint_bounds(A, W, N0, L0, K, parent=False):
    from scipy.linalg import solve
    keep = np.r_[(np.arange((2*N0+1)*K) % K) < L0, np.zeros(
        A.x.shape[1]-(2*N0+1)*K-1, bool), True]
    if parent:
        cols = mask((A.x.shape[1]-1)//(2*K), K, parent=True)
        rows = mask(N0, L0, parent=True)
        W = W[:, cols]
        A = A[:, cols]
        keep = keep[cols]
        Z = np.zeros((len(rows), len(W.x)))
        Z[rows] = solve(A.x[rows][:, keep].T, W.x[:, keep].T)
    else:
        Z = solve(A.x[:, keep].T, W.x[:, keep].T)
    zn = norm(Ball(Z))
    # Frobenius error in the product. Absolute rounding error uses
    # || |Z|^T |A| ||_F <= ||Z||_F ||A||_F.
    residual = dot(np.ascontiguousarray(Z.T), A.x) - W.x
    eps = inflate(norm(Ball(residual)) + norm(Ball(W.r)) +
                  zn*(norm(Ball(A.r))+8*len(Z)*U*norm(A)), len(Z))
    energy = 0.
    linear = blocks(L0, L0)
    for n in range(N0+1):
        G = linear(n)[0]
        if n == 0:
            G = G[L0:, L0:]
        part = Ball(Z[span(n, L0)])
        term = part*(G @ part)
        energy += (2 if n else 1)*np.sum(term.upper())
    energy += np.sum(Z[-1]**2)
    return float(inflate(norm_root(energy), Z.size)), float(eps)


def field_norm(coeff, db):
    a, ay = fields(coeff)
    w = rounded(np.sqrt(2/(2*np.arange(a.x.shape[-1])+1)))
    q = rounded(13*np.arange(a.x.shape[0])[:, None, None]/10)
    return float(inflate(norm_root(norm(ay*w)**2+norm(a*q*w)**2+db**2), 20))


def verify(data, N0=18, L0=28, verbose=False):
    if not (1 <= N0 <= 34 and 1 <= L0 <= 46):
        raise ValueError("invalid adjoint truncation")
    if (data['N'], data['L'], data['bits']) != (34, 46, 49):
        raise ValueError("unexpected resolution")
    values = data['coeff']
    if any(type(v) is not int or abs(v) >= 2**53 for r in values for v in r):
        raise ValueError("coefficient is not exactly representable")
    if type(data['b']) is not int or abs(data['b']) >= 2**53:
        raise ValueError("invalid parameter")
    coeff = np.array(values, dtype=float)/2.**49
    b = data['b']/2.**49
    if coeff.shape != (69, 46) or coeff[2, 0] != 1:
        raise ValueError("wrong shape or normalization")
    for i, row in enumerate(values):
        n = (i+1)//2
        if n % 2 == 0 and any(c and (j+n//2+1) % 2 for j, c in enumerate(row)):
            raise ValueError("parent has incorrect parity")
    if not abs(coeff[3, 0]) > 1.:
        raise ValueError("missing second harmonic")
    a, ay = fields(coeff)
    B, D = energy_constants(a, ay, b)
    if B > 155 or D > 7:
        raise ValueError("energy bounds exceeded")
    if verbose:
        print('B, D, b', B, D, b, flush=True)
    F, _, _ = system(coeff, b, a, ay, 34, 46, True)
    eta = norm(F[:, :1])
    if verbose:
        print('eta, numerical part, interval errors', eta, norm(Ball(F.x[:, 0])), norm(Ball(F.r[:, 0])), flush=True)
    if not eta < 2.e-10:
        raise ArithmeticError("the primal defect exceeds its threshold")
    A, N, K = system(coeff, b, a, ay, N0, L0, False)
    W = observations(B, D, N, K)
    if verbose:
        print('A, W', A.x.shape, W.x.shape, flush=True)
    C, e = adjoint_bounds(A, W, N0, L0, K)
    if verbose:
        print('C, epsilon', C, e, flush=True)
    Cp, ep = adjoint_bounds(A, W, N0, L0, K, True)
    if verbose:
        print("parent", Cp, ep, flush=True)
    from scipy.linalg import solve
    ix = np.flatnonzero(mask(N0, K, L0))[:-1]
    ir = np.flatnonzero(mask(N0, 99, L0))[:-1]
    deriv = solve(A.x[:, np.r_[ix, -1]], -F.x[np.r_[ir, -1], 1])
    y = np.zeros(coeff.size+1)
    y[np.r_[np.flatnonzero(mask(N0, 46, L0))[:-1], -1]] = deriv
    del A, W
    T, _, _ = system(coeff, b, a, ay, 34, 46, True, y)
    rho = norm(T[:, :1]+T[:, 1:])
    Y = field_norm(y[:-1].reshape(coeff.shape), y[-1])
    V = field_norm(coeff*((np.arange(69)[:, None]+1)//2 % 2), 0.)
    if verbose:
        print("rho, Y, V, db/ds, mean j0 derivative", rho, Y, V, y[-1], y[0], flush=True)
    return eta, C, e, Cp, ep, rho, Y, V, y[-1], y[0]
