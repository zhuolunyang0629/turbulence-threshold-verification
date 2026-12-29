"""Independent integer check of Note 04, Theorem 1.1.

The input alone is shared with subharmonic.py. Use monomials, integrate the
convection term by parts, and do all comparisons over the rationals. No
assumption on floating point is required for the candidate solves: the actual
trial vectors are the rounded integers. Run with Python 3.10+, NumPy, SciPy.
"""

import argparse
from fractions import Fraction as Q
import json
from math import isqrt, lcm
from pathlib import Path

import numpy as np
from scipy.linalg import solve


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def sq(x):
    return sum(i*i for i in x.flat)


def ceilroot(x):
    """Upper bound on the square root of a nonnegative rational."""
    scale = 10**18
    return Q(isqrt(int(x * scale**2)) + 1, scale)


def ip(f):
    g = [Q(0)] + [Q(a, i+1) for i, a in enumerate(f)]
    g[0] = -sum(g[::2]) + sum(g[1::2])
    return g


def polynomials(K):
    """Bonnet recurrence, then integration in monomials from -1."""
    leg = [[Q(1)], [Q(0), Q(1)]]
    for k in range(1, K+3):
        leg.append([((2*k+1)*a-k*b)/(k+1)
                    for a, b in zip([Q(0)]+leg[k], leg[k-1]+[Q(0), Q(0)])])
    d, t, dt = [], [], []
    for j in range(K):
        d.append([(isqrt(2*j+2)+1)*a for a in ip(leg[j+1])])
        dt.append([(isqrt(2*j+4)+1)*a for a in ip(leg[j+2])])
        t.append(ip(dt[-1]))
    den = lcm(*(x.denominator for table in (leg, d, t, dt) for f in table for x in f))
    def scale(table):
        return np.array([[int(x*den) for x in f]+[0]*(K+4-len(f))
                         for f in table], dtype=object)
    return den, scale(leg), np.stack([scale(d), scale(t), scale(dt)])


def dy(a):
    v = np.zeros_like(a)
    v[..., :-1] = a[..., 1:]*np.arange(1, a.shape[-1], dtype=object)
    return v


def tenths(n):
    """Ten times the signed frequency, including exact rational strides."""
    k = 13*n
    require(int(k) == k, 'wall-parallel frequency in tenths')
    return int(k)


def factors(n):
    # Denominator 10. Third component represents the coefficient after /i.
    return (10, tenths(abs(n)), 10 if n > 0 else -10 if n < 0 else 0)


def block(n, i, length):
    r = 2*abs(n) - int(i != 0)
    return slice(r*length, (r+1)*length)


def mu(n):
    return 2 if n else 1


def active(n):
    return range(3 if n else 1)


def approx(x, den, unit):
    """Nearest integer to x * unit/den. Ties towards +infinity."""
    require(x.dtype == object and type(den) is int and den > 0, 'integer quantization')
    return ((x*unit + den//2)//den).astype(np.int64)


def candidate(x, unit):
    require(np.isfinite(x).all(), 'nonfinite solver proposal')
    return np.array([int(round(float(a)*unit)) for a in x.flat],
                    dtype=object).reshape(x.shape)


class Check:
    def __init__(self, N=34, L=46, H=18, J=28):
        self.N, self.L, self.H, self.J = N, L, H, J
        self.K = K = 2*L+7
        self.W = L+J+7
        self.D, self.leg, self.u = polynomials(K)
        self.du = dy(self.u)
        # Mean integral of y^i, common denominator I for all triples.
        self.I = lcm(*range(1, 3*(K+4)+1, 2))
        self.mom = np.array([self.I//(i+1) if i % 2 == 0 else 0
                             for i in range(3*(K+4))], dtype=object)
        self.M = self.hankel(K+4, K+4)
        self.scale = 2**49
        self.F = 10*self.D*self.scale
        self.unit = 2**32  # quantization of A, P and Gram
        self.coeff = 2**36  # adjoint proposal

    def hankel(self, i, j):
        return self.mom[np.add.outer(np.arange(i), np.arange(j))]

    def field(self, c, stride=1):
        n, length = self.N, self.L
        vals = np.zeros((2*n+1, 3, length+4), dtype=object)
        for m in range(-n, n+1):
            for i in active(m):
                s = factors(stride*m)[i]
                vals[m, i] = s*(c[block(m, i, length)] @ self.u[i, :length, :length+4])
        return vals

    def bounds(self, x, b):
        # Project monomials to Legendre coefficients by exact moments.
        L = self.L+4
        proj = self.leg[:L, :L] @ self.M[:L, :L]
        proj *= (2*np.arange(L, dtype=object)+1)[:, None]
        den = self.F*self.D*self.I
        a = x @ proj.T
        ay = dy(x) @ proj.T
        gradients = []
        for parity in (0, 1):
            indices = [n for n in range(-self.N, self.N+1) if n % 2 == parity]
            total = 0
            for i in range(3):
                total += sum(10*sum(abs(ay[n, i])) for n in indices)**2
                total += sum(13*abs(n)*sum(abs(a[n, i])) for n in indices)**2
            gradients.append(ceilroot(Q(total, (10*den)**2)))
        odd = [n for n in range(-self.N, self.N+1) if n % 2]
        vmax = sum(sum(sum(abs(a[n, i])) for n in odd)**2 for i in range(3))
        pair = sum(f @ self.M[:L, :L] @ f for row in x for f in row[:2])
        B = (Q(b, self.scale)+gradients[0]+gradients[1]/2+
             Q(3*vmax, 4*den**2)+1)
        D = ceilroot(Q(pair, self.I*self.F**2))+Q(3, 2)
        require(B <= 155 and D <= 7, 'energy constants')
        return B, D

    def energy(self, x, scalar, stride=1):
        dx = dy(x)
        M = self.M[:x.shape[-1], :x.shape[-1]]
        val = sum(100*(df @ M @ df)+(tenths(stride*n))**2*(f @ M @ f)
                  for n in range(-self.N, self.N+1)
                  for f, df in zip(x[n], dx[n]))
        return Q(val, 100*self.F**2*self.I)+Q(scalar, self.scale)**2

    def defects(self, x, b, y=None, db=0, stride=1):
        """Integer weak residuals, ordered flux products, all test modes.

        Return G_0 and H, or DG_0 Y + H, with a common denominator.
        The normalization is checked separately.
        """
        K, N = self.K, self.N
        size = x.shape[-1]
        a = x if y is None else y
        D = 10*self.D
        M = self.hankel(K+4, 2*size-1)
        T, Ty = self.u @ M, self.du @ M
        den = 100*self.F**2*D*self.I
        out = np.zeros((2, (4*N+1)*K), dtype=object)
        for n in range(2*N+1):
            q = tenths(stride*n)
            flux = np.zeros((2, 2, 3, 2*size-1), dtype=object)
            for m in range(n-N, N+1):
                h = n-m
                odd = (m % 2)*(h % 2)
                pairs = [(x[h], x[m])] if odd or y is None else [(x[h], y[m]), (y[h], x[m])]
                for u, v in pairs:
                    for d in (0, 1):
                        for i in active(n):
                            flux[odd, d, i] += np.convolve(u[d+1], v[i])
            for i in active(n):
                r = block(n, i, K)
                for odd in (0, 1):
                    val = -100*(Ty[i] @ flux[odd, 0, i])-10*q*(T[i] @ flux[odd, 1, i])
                    if n <= N and not odd:
                        val += 100*self.F*(Ty[i, :, :size] @ dy(a[n, i]))
                        mass = q*q*self.F*a[n, i]
                        if i != 2:
                            mass -= 100*D*(b*a[n, 1-i]+db*x[n, 1-i])
                        val += T[i, :, :size] @ mass
                    out[odd, r] += mu(n)*factors(stride*n)[i]*val
        if y is not None:
            out[0] += out[1]
        return out, den

    def linear(self, n):
        """Exact weak stiffness and negative coupling. Columns include tails."""
        J, W, D = self.J, self.W, 10*self.D
        g, c = [np.zeros((mu(n)*J, mu(n)*W), dtype=object) for _ in range(2)]
        for i in active(n):
            row = slice((mu(n)-1-int(bool(i)))*J, (mu(n)-int(bool(i)))*J)
            col = slice((mu(n)-1-int(bool(i)))*W, (mu(n)-int(bool(i)))*W)
            f, df = self.u[i], self.du[i]
            k = mu(n)*factors(n)[i]**2
            g[row, col] += k*(100*(df[:J] @ self.M @ df[:W].T)
                              +(13*n)**2*(f[:J] @ self.M @ f[:W].T))
            if n and i != 2:
                opp = slice(i*W, (i+1)*W)
                c[row, opp] = -100*mu(n)*10*(13*n)*(f[:J] @ self.M @ self.u[1-i, :W].T)
        return g, c, 100*self.I*D**2

    def derivative(self, x, c, b):
        """Rectangular weak derivative and test Gram, rounded once per entry."""
        N, L, H, J, W = self.N, self.L, self.H, self.J, self.W
        D = 10*self.D
        A = np.zeros(((2*H+1)*J+1, (2*(H+N)+1)*W+1), dtype=np.int64)
        M = np.zeros((len(A), len(A)), dtype=np.int64)
        # Each table has test i, trial j and base component r. Use the
        # symmetry of the quadratic flux rather than differentiating the base.
        mom = self.hankel(x.shape[-1], J+4+W+4-1)
        hank = np.add.outer(np.arange(J+4), np.arange(W+4))
        U = self.u[:, :J, :J+4]
        V = self.u[:, :W, :W+4]
        tables = []
        for h in range(N+1):
            T = (x[h] @ mom)[:, hank]
            tables.append([(dy(U[i]) @ T[1] @ V[i].T, U[i] @ T[2] @ V[i].T,
                            dy(U[i]) @ T[i] @ V[1].T, U[i] @ T[i] @ V[2].T)
                           for i in range(3)])
        for n in range(H+1):
            g, coupling, den = self.linear(n)
            test = slice(max(0, 2*n-1)*J, (2*n+1)*J)
            trial = slice(max(0, 2*n-1)*W, (2*n+1)*W)
            M[test, test] = approx(g.reshape(len(g), -1, W)[:, :, :J].reshape(len(g), -1),
                                   den, self.unit)
            y = c[max(0, 2*n-1)*L:(2*n+1)*L].reshape(-1, L)
            column = coupling.reshape(len(g), -1, W)[:, :, :L].reshape(len(g), -1) @ y.ravel()
            A[test, -1] = approx(column, den*self.scale, self.unit)
            row = np.zeros((len(g), A.shape[1]-1), dtype=object)
            row[:, trial] = self.F*g+D*b*coupling
            for m in range(n-N, n+N+1):
                if n % 2 == 0 and m % 2:
                    continue
                h = n-m
                z = 1 if h >= 0 else -1
                for i in active(n):
                    u, w, v, a = tables[abs(h)][i]
                    r = slice((mu(n)-1-int(bool(i)))*J, (mu(n)-int(bool(i)))*J)
                    t = -mu(n)*factors(n)[i]
                    if not m and i:
                        continue
                    row[r, block(m, i, W)] += (t*factors(m)[i])*(100*u + 130*n*z*w)
                    if m:
                        t *= z if i == 2 else 1
                        row[r, block(m, 1, W)] += (t*factors(m)[1]*100)*v
                        row[r, block(m, 2, W)] += (t*factors(m)[2]*130*n)*a
            A[test, :-1] = approx(row, den*self.F, self.unit)
        A[-1, 2*W] = M[-1, -1] = self.unit
        return A, M

    def observations(self):
        W, limit = self.W, self.N+self.H
        width = (2*limit+1)*W+1
        require(min((13*(limit+1))**2, 100*W*(W+1))*5 >= 1200*155,
                'an observation may be missing')
        # Legendre coefficients of the basis, derived from monomials.
        F = self.u[:, :W] @ self.M @ self.leg[:W].T
        F *= (2*np.arange(W, dtype=object)+1)
        rows = []
        for n in range(limit+1):
            for k in range(W):
                d = 155*1200-5*((13*n)**2+100*k*(k+1))
                if d <= 0:
                    break
                p = isqrt((d*mu(n)*4096**2)//(1200*(2*k+1))) + 1
                for i in active(n):
                    row = np.zeros(width, dtype=np.int64)
                    row[block(n, i, W)] = approx(F[i, :, k]*p*factors(n)[i],
                                                 self.D**2*self.I*4096*10, self.unit)
                    rows.append(row)
        row = np.zeros(width, dtype=np.int64)
        row[-1] = 4*self.unit
        rows.append(row)
        return np.stack(rows)

    def adjoints(self, A, M, P, parent):
        H, J, W = self.H, self.J, self.W
        def indices(n, width, length):
            idx = [r*width+j for r in range(2*n+1)
                   if not parent or ((r+1)//2) % 2 == 0 for j in range(length)]
            return idx if parent else idx+[-1]
        rows = indices(H, J, J)
        cols = indices(H+self.N, W, W)
        small = indices(H, W, J)
        z = solve(A[np.ix_(rows, small)].astype(float).T,
                  P[:, small].astype(float).T, assume_a='gen')
        Z = candidate(z, self.coeff)
        # Retain every observation, even when the restricted right hand side
        # vanishes. In particular, compare against the full width of P.
        R = Z.T
        p = P[:, cols]
        a = A[np.ix_(rows, cols)]
        gram = M[np.ix_(rows, rows)]
        # Compute exact Z' A - P and trace Z' M Z. Each matrix product
        # is on signed digits with no int64 overflow. Accumulate as Python ints.
        zz = sq(Z)
        zbound = ceilroot(Q(zz, self.coeff**2))
        residual2 = sq(int_product(R, a) - self.coeff*p.astype(object))
        deltaA = ceilroot(Q(a.size, 4*self.unit**2))
        deltaP = ceilroot(Q(p.size, 4*self.unit**2))
        eps = ceilroot(Q(residual2, (self.unit*self.coeff)**2)) + deltaP + zbound*deltaA
        GZ = int_product(gram, Z)
        energy = Q((GZ*Z).sum(), self.unit*self.coeff**2)
        C = ceilroot(energy+Q(len(gram)*zz, 2*self.unit*self.coeff**2))
        return C, eps


def int_product(A, B):
    """Exact AB with int64 digit products and arbitrary-precision sums."""
    width = A.shape[1]
    require(width == B.shape[0] and width <= 2048, 'digit product dimension')
    base = 2**25

    def digits(a):
        v = a.astype(object)
        while v.any():
            # Truncation towards zero leaves signed digits of size < base.
            d = np.sign(v)*(abs(v) % base)
            yield np.ascontiguousarray(d, dtype=np.int64)
            v = (v-d)//base

    answer = np.zeros((len(A), B.shape[1]), dtype=object)
    parts = [np.ascontiguousarray(t.T) for t in digits(B)]
    for i, p in enumerate(digits(A)):
        for j, q in enumerate(parts):
            answer += (p @ q.T).astype(object)*(base**(i+j))
    return answer


def reported(eta, divided, parent, slope):
    """Optional comparisons for the tighter values printed in Note 04."""
    require(0 <= eta < Q('1.014e-10'), 'reported residual')
    for (C, eps), upper, bound in [(divided, 92, '.033'), (parent, 20, '.016')]:
        require(0 <= C < upper and 0 <= eps < Q(bound), 'reported adjoints')
    require(0 <= slope < Q('1.085e-6'), 'reported slope')


def audit(data, verbose=True, check_reported=False):
    require((data['N'], data['L'], data['bits']) == (34, 46, 49), 'roll mesh')
    v = Check()
    c = np.array(data['coeff'], dtype=object)
    b = data['b']
    require(c.shape == (69, 46) and all(type(a) is int for a in c.flat)
            and type(b) is int and b == 8626838481498119, 'integer field')
    require(c[2, 0] == v.scale and abs(c[3, 0]) > v.scale, 'normalization or period')
    for i, f in enumerate(c):
        n = (i+1)//2
        if n % 2 == 0:
            require(not any(f[(n//2) % 2::2]), 'parent symmetry')
    c = c.ravel()
    x = v.field(c)
    B, D = v.bounds(x, b)
    f, den = v.defects(x, b)
    eta = ceilroot(Q(sq(f[0]), den**2))
    if verbose:
        print('B, D, eta bounds ~', *map(float, [B, D, eta]), flush=True)
    require(eta < Q('2e-10'), 'primal residual')
    A, M = v.derivative(x, c, b)
    P = v.observations()
    if verbose:
        print('A and P dimensions', A.shape, P.shape, flush=True)
    comparisons = []
    for parent in [False, True]:
        C, eps = v.adjoints(A, M, P, parent)
        if verbose:
            print('parent' if parent else 'divided', 'C, epsilon bounds ~', float(C), float(eps), flush=True)
        require(C < 100 and eps < Q('.04'), 'adjoint inequality')
        comparisons.append((C, eps))
    def truncation(length):
        return np.array([i*length+j for i in range(2*v.H+1) for j in range(v.J)])
    square = A[:, np.r_[truncation(v.W), -1]].astype(float)/v.unit
    rhs = [-float(Q(a, den)) for a in f[1, truncation(v.K)]]+[0.]
    y = np.zeros(len(c)+1, dtype=object)
    y[np.r_[truncation(v.L), -1]] = candidate(solve(square, rhs), v.scale)
    require(y[2*v.L] == 0, 'slope normalization')
    h = v.field(y[:-1])
    g, den = v.defects(x, b, h, y[-1])
    rho = ceilroot(Q(sq(g[0]), den**2))
    Y = ceilroot(v.energy(h, y[-1]))
    odd = x.copy()
    for n in range(-v.N, v.N+1, 2):
        odd[n] = 0
    V = ceilroot(v.energy(odd, 0))
    db, m = Q(y[-1], v.scale), Q(y[0], v.scale)
    if verbose:
        print('rho, Y, V, db, m ~', *map(float, [rho, Y, V, db, m]), flush=True)
    require(rho < Q('2e-6') and Y < 2 and V < 5, 'slope defect')
    require(Q('.570') < db < Q('.572') and Q('.061') < m < Q('.062'), 'components')
    implications(Q(b, v.scale))
    if check_reported:
        reported(eta, *comparisons, rho)


def implications(b):
    # Recheck the analytic part with the *published* bounds, independently of
    # all extra margin obtained in the integer calculations.
    t, r, s, a = Q(1, 250), Q(1, 10**7), Q(1, 10**8), Q(1, 250)
    require(t+(Q(1, 25)+100*t)**2 < Q(1, 4), 'inverse')
    require(Q('2e-10')+10*r*r < t*r and 20*r < t, 'onset')
    z = r+s*(2+a)
    res = Q('2e-6')+40*r+4*r*(10+r)+s*(40+8*(10+2*r+2*s))
    var = 20*z+8*s*(5+z)
    require(var < Q('3e-6') and res < Q('1.2e-5') and res+var*a < t*a, 'branch')
    require(Q('.56') < Q('.570')-a and Q('.572')+a < Q('.58'), 'direction')
    for R, lo, hi, jl, jh in [(150, '1.58226032', '1.58226038', '.70', '.90'),
                              (200, '1.18115312', '1.18115316', '.95', '1.20')]:
        lo, hi = Q(lo), Q(hi)
        require(0 < lo < hi < R//2 and 0 < b-r and lo*(R-lo) < (b-r)**2
                and (b+z)**2 < hi*(R-hi), 'rotation')
        require(3*hi*Q(jl) < 4*(b-r)*(Q('.061')-a)
                and 4*(b+z)*(Q('.062')+a) < 3*lo*Q(jh), 'flux')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, nargs='?',
                   default=Path(__file__).resolve().parents[1]/'data/roll-subharmonic.json')
    p.add_argument('--reported', action='store_true',
                   help='also check the sharper bounds of the independent run')
    args = p.parse_args()
    audit(json.loads(args.source.read_text()), check_reported=args.reported)
    print('Integer comparisons passed for both Reynolds numbers.')
