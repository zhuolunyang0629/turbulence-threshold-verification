"""Finite-rank energy inequalities in the gradient norm.

The low and high coefficient sets are disjoint, not energy-orthogonal.
The rectangular blocks include the stiffness couplings across the cut.
See Note 05. Only the trial factors use unverified linear algebra.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve, solve

from .roll import norm_root, Ball, U, dot, inflate, norm, transpose


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


@dataclass
class Endpoint:
    A: Ball
    G: Ball
    low: np.ndarray
    P: np.ndarray
    margin_error: float


def represent(H, blocks):
    """Fit H on the high fields, with the exact Gram residual beyond the cut.

    Each successive block gives every row up to the finite test length and
    enough columns to include the entire bandwidth outside that length.
    """
    X = np.empty_like(H)
    total = 0.
    start = 0
    for G in blocks:
        length = G.x.shape[0]
        end = start+length
        h = H[:, start:end]
        x = solve(G.x[:, :length], h.T, assume_a='pos').T
        X[:, start:end] = x
        e = dot(x, G.x)
        e[:, :length] -= h
        # The norm estimate includes the subtraction and the assembly radius.
        r = norm(Ball(e)) + norm(Ball(x))*(norm(Ball(G.r))+8*length*U*norm(G))
        total += r*r
        start = end
    check(start == H.shape[1], 'missing high Gram block')
    return X, float(inflate(norm_root(total), 10000))


def penalty(S, low, blocks, tail=0.25):
    """S = sym L - delta G on low rows. Tail dominates 'tail' times I."""
    check(tail == 0.25, 'this comparison uses tail = 1/4')
    m, n = S.x.shape
    check(len(low) == m and len(np.unique(low)) == m and min(low) >= 0
          and max(low) < n and n <= 10000, 'invalid low indices')
    high = np.ones(n, bool)
    high[low] = False
    B = S.x[:, low]
    H = np.ascontiguousarray(2*S.x[:, high])
    # Candidate observations cancel only the negative and nearly null
    # eigenvalues. No assumption is made about the number so found.
    margin = 2.**-7
    X, rem = represent(H, blocks)
    T = B-X@H.T
    T = .5*(T+T.T)
    d, v = eigh(T, subset_by_value=(-np.inf, 2*margin))
    P = np.ascontiguousarray(np.sqrt(3*margin-d)[:, None]*v.T)
    R = np.linalg.cholesky(T+P.T@P-margin*np.eye(m))
    # Compare the entire factorization with explicit binary64 dot products.
    # Frobenius norm bounds on the assembly and the three product errors.
    size = norm(Ball(X))
    err = norm(Ball(S.r))
    residual = B - margin*np.eye(m) + dot(P.T, P) - dot(X, H.T) - dot(R, R.T)
    mag = (norm(Ball(B)) + m*margin + norm(Ball(P))**2 +
           size*norm(Ball(H)) + norm(Ball(R))**2)
    rho = rem+2*err
    discrepancy = (norm(Ball(residual))+err+2*err*size+rho*(size+rho)
                   + 16*n*U*mag)
    discrepancy = float(inflate(discrepancy, 10000))
    check(discrepancy < margin, f'factor error {discrepancy}, high-mode residual {rho}')
    return P, discrepancy


def chord(left, right):
    """Uniform C and epsilon for the segment between two operators.

    Each endpoint's observations are tested against both operators. Affine
    interpolation of the tests gives a quadratic adjoint error on the chord.
    """
    ix = left.low
    check(np.array_equal(ix, right.low) and left.A.x.shape == right.A.x.shape,
          'incompatible endpoint blocks')
    P = np.concatenate([left.P, right.P], axis=0)
    rhs = np.zeros((len(P), left.A.x.shape[1]))
    rhs[:, ix] = P
    groups = [slice(None, len(left.P)), slice(len(left.P), None)]
    C, e = np.zeros(2), np.zeros(2)
    tests = []
    for end in (left, right):
        Z = Ball(lu_solve(lu_factor(end.A.x[:, ix].T), P.T))
        tests.append(Z)
        trace = (Z*(end.G @ Z)).upper()
        defect = transpose(Z) @ end.A - rhs
        for j, ids in enumerate(groups):
            bound = inflate(np.sum(trace[:, ids]), trace.size)
            C[j] = np.maximum(C[j], inflate(np.sqrt(bound)))
            e[j] = np.maximum(e[j], norm(defect[ids]))
    cross = transpose(tests[0]-tests[1]) @ (left.A-right.A)
    for j, ids in enumerate(groups):
        e[j] = inflate(e[j]+.25*norm(cross[ids]))
    check(np.isfinite(C).all() and np.isfinite(e).all(), 'nonfinite adjoint bounds')
    return max(C), max(e)
