"""Check velocity and gradient envelopes outside the central pipe layer.

Every bound is tested strictly by integer arithmetic on the dyadic proposal supplied by
the numerical profile track. The printed decimal values only summarize the
comparisons. This program does not check the residual or an inverse matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipe-compute"))
from pipe_profile import E, S0, A0, B0, read_dyadic, slabs, Ray, jtimes

H0 = 1 + 10 * E


def require(test, message):
    if not test:
        raise ArithmeticError(message)


@lru_cache(None)
def bernstein_transform(length: int):
    """T[j,r] represents P_j(2t-1) in degree length-1 Bernstein form."""
    n = length - 1
    denom = math.lcm(*(math.comb(n, r) for r in range(n + 1)))
    a = np.zeros((length, length), dtype=object)
    for j in range(length):
        for r in range(length):
            val = sum((-1) ** (j-k) * math.comb(j, k)**2 *
                      math.comb(n-j, r-k)
                      for k in range(max(0, r+j-n), min(r, j)+1))
            a[j, r] = val * (denom // math.comb(n, r))
    return a, denom


def controls(ray: Ray):
    mat, denom = bernstein_transform(ray.num.shape[-1])
    return ray.num @ mat, ray.den * denom


def point_norm2(ray: Ray):
    """Bound the squared Euclidean norm by convexity of Bernstein controls.

    Array axes are component(s), horizontal real harmonic, Legendre index.
    """
    v, d = controls(ray)
    a = np.abs(v).sum(axis=-2).reshape(-1, v.shape[-1])
    return Q(int(np.max(np.sum(a*a, axis=0))), d*d)


def angle_norm2(ray: Ray, harmonic_numbers, shift=1):
    """Bound sum (shift+|j|) |field_j| for complex angular coefficients."""
    v, d = controls(ray)
    weights = (shift + np.asarray(harmonic_numbers, dtype=object))[:, None]
    if not len(weights):
        return Q(0)
    a = (np.abs(v)*weights).reshape(-1, v.shape[-1]).sum(axis=0)
    return Q(int(max(a)), d)**2


def scalar_norm2(ray: Ray):
    v, d = controls(ray)
    return Q(int(np.max(np.abs(v))), d)**2


def weight(f, ray, power, normalized=True):
    for _ in range(power):
        ray = jtimes(ray, f.l, f.r)
    if normalized:
        ray = ray.times(H0**(-power))
    return ray


def strip_bounds(f, region):
    """Bounds on a single slab, squared."""
    n = f.h.n
    mean = (f.h.m == 0) & (n > 0)
    waves = f.h.m != 0
    p, q = f.V[1:, mean], f.V[:1, mean]
    grad_mean = f.G[:, :, mean]
    grad_q = f.G[:1, :, mean]
    w, grad_w = f.V[:, waves], f.G[:, :, waves]
    d_num = f.mean.num.copy()*f.speed.denominator
    d_num[0] += f.mean.den*f.speed.numerator
    d = Ray(d_num, f.mean.den*f.speed.denominator)
    bounds = dict(d=scalar_norm2(d), dp=scalar_norm2(f.dmean),
                  Q=point_norm2(q), P=point_norm2(p),
                  G=point_norm2(grad_mean),
                  F=point_norm2(w), GF=point_norm2(grad_w))
    if region == "outer":
        hp = weight(f, p, 1, normalized=False)
        bounds.update(hP=point_norm2(hp),
                      hP1=angle_norm2(hp, n[mean]),
                      GQ1=angle_norm2(grad_q, n[mean]),
                      GQ0=angle_norm2(grad_q, n[mean], 0),
                      W2F=point_norm2(weight(f, w, 2)),
                      W4GF=point_norm2(weight(f, grad_w, 4)))
    return bounds


def rows(f):
    if f.r <= -10:
        return "outer"
    if -10 <= f.l and f.r <= -4:
        return "left"
    if -4 <= f.l and f.r <= 4:
        return None
    if 4 <= f.l and f.r <= 6:
        return "right"
    if f.l >= 6:
        return "axis"
    raise ArithmeticError(f"Split slab [{f.l},{f.r}] at envelope boundary")


def collect(path, verbose=False):
    p, c, s, bits = read_dyadic(path)
    require((A0, B0, E, S0) == (Q(403, 512), Q(3, 2), Q(3, 22), 210),
            "Profile constants differ from the exterior estimates")
    data = {r: {} for r in ("outer", "left", "right", "axis")}
    for slab in slabs(p, c, s, bits):
        name = rows(slab)
        if name is None:
            continue
        raw = strip_bounds(slab, name)
        if verbose:
            print(f"{float(slab.l):9.3f}  {name:6s}",
                  " ".join(f"{k}={math.sqrt(x):.6g}" for k, x in raw.items()))
        for k, x in raw.items():
            if k not in data[name] or x > data[name][k][0]:
                data[name][k] = (x, slab.l, slab.r)
    return data


COMPACT = dict(d="130", dp="10", Q="70", P=".35", G="75",
               F=".125", GF=".25")
LIMITS = {
    "left": COMPACT,
    "right": {**COMPACT, "Q": "10", "G": "10"},
    "axis": {**COMPACT, "dp": ".1", "Q": "10", "G": ".01", "GF": ".01"},
    "outer": dict(d="130", dp=".15", Q="12", P=".025", G="12",
                  F=".00005", GF=".0002", hP=".03", hP1=".055",
                  GQ1="24", GQ0="12", W2F=".00005", W4GF=".0002"),
}


def verify(path, verbose=False):
    print("Input", path, "sha256", hashlib.sha256(Path(path).read_bytes()).hexdigest())
    data = collect(path, verbose)
    failed = []
    for name, fields in data.items():
        require(set(fields) == set(LIMITS[name]), f"Incomplete strip {name}")
        print(name)
        for key, (bound, left, right) in fields.items():
            limit = LIMITS[name][key]
            ok = bound < Q(limit)**2
            if not ok:
                failed.append(f"{name}/{key}")
            print(f"  {key:6} {math.sqrt(bound):14.7g}  < {limit:9}"
                  f" on [{left}, {right}]  {'ok' if ok else 'FAILED'}")
    require(not failed, "Failed bounds " + " ".join(failed))
    print("All exterior velocity and gradient envelopes passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", type=Path)
    cli.add_argument("--verbose", action="store_true")
    args = cli.parse_args()
    verify(args.profile, args.verbose)
