"""Exact coefficient and strain bounds on the compact pipe slabs.

Grid values use fixed-point integer products with a uniform rounding allowance.
Every trigonometric table entry is checked by the cosine half-angle recursion.
Each matrix lower bound is checked by the three leading principal minors.
The optional proposal mode selects a table. Verification uses no optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import numpy as np

from envelopes import B0, A0, S0, E, require, read_dyadic, slabs, Ray, controls
from pipe_profile import dY

HERE = Path(__file__).resolve().parent
TABLE = HERE / "compact.dat"
# Powers of two for integer coefficient, trigonometric and final grid scales.
C = 1 << 25
T = 1 << 23
G = 1 << 9
TRIG_BITS = 100
F = 1 << TRIG_BITS


@lru_cache(None)
def cosine_bounds(k, n):
    """Integer enclosure at precision F for cos(2*pi*k/n), n dyadic."""
    require(n >= 2 and n & (n-1) == 0, "dyadic angular grid")
    k = k % n
    if not k:
        return F, F
    if 2*k == n:
        return -F, -F
    if 4*k == n or 4*k == 3*n:
        return 0, 0
    a, b = cosine_bounds(k, n//2)
    lo = math.isqrt((F+a)*(F//2))
    hi = min(F, math.isqrt((F+b)*(F//2))+1)
    return (-hi, -lo) if n < 4*k < 3*n else (lo, hi)


@lru_cache(None)
def trig(count: int, grid: int):
    """Rows at equally spaced angles, columns 1, cos, sin, cos2, sin2, ..."""
    n = int(grid)
    require(n >= 4 and n & (n-1) == 0, "angular grid")
    out = np.empty((n, count), dtype=np.int64)
    for j in range(n):
        for c in range(count):
            freq = (c+1)//2
            a, b = cosine_bounds(freq*j-(n//4 if c > 0 and c % 2 == 0 else 0), n)
            value = (T*(a+b)+F)//(2*F)
            require(-T <= value <= T and (value-1)*F <= T*a and
                    T*b <= (value+1)*F, "trigonometric error")
            out[j,c] = value
    return out


def coefs(ray, nx, nz):
    """Reorder the angular index as X-major and put the radial controls first."""
    val, den = controls(ray)
    require(val.shape[-2] == nx*nz and nx*nz <= 47000, "angular dimension")
    a = np.moveaxis(val, -1, 0).reshape(val.shape[-1], -1, nx, nz)
    require(int(np.max(np.abs(a).sum(axis=(-1,-2)))) <= 2048*den,
            "horizontal coefficient sum")
    u = (a*C + den//2)//den
    return np.asarray(u, dtype=np.int64), a, den


def grid_eval(a, nx, nz):
    """The horizontal value on the dyadic grid is enclosed within 4/G."""
    sx, sz = a.shape[-2:]
    require(sx*sz <= 47000 and sz <= 241 and
            np.max(np.abs(a).sum(axis=(-1,-2))) <= 2049*C, "fixed-point range")
    # Full transform before shifting is below 2^60 in absolute sum.
    z = (trig(sx, nx) @ a + T//2)//T
    z = (z @ trig(sz, nz).T + T//2)//T
    return (z + C//G//2)//(C//G)


def bilinear_error(a, denominator, nx, nz, components=True):
    """Integer multiple of 1/G bounding angular interpolation for any control.

    The coefficient expression for each physical entry includes both variables.
    For a symmetric matrix, use its maximum absolute row sum. For vectors and
    arrays use the Frobenius norm. Interpolation does not use gridded derivatives.
    """
    sx, sz = a.shape[-2:]
    mm = np.asarray([(j+1)//2 for j in range(sx)], dtype=object)
    nn = np.asarray([(j+1)//2 for j in range(sz)], dtype=object)
    factors = mm[:,None]**2*nz**2 + nn[None,:]**2*nx**2
    bounds = np.sum(np.abs(a)*factors, axis=(-1,-2))
    if components:
        mx = int(np.max(np.sum(bounds*bounds, axis=1)))
        bound = math.isqrt(mx)+int(mx > 0)
    else:
        # xx yy zz xy xz yz
        row = bounds[:, :3].copy()
        row[:,0] += bounds[:,3]+bounds[:,4]
        row[:,1] += bounds[:,3]+bounds[:,5]
        row[:,2] += bounds[:,4]+bounds[:,5]
        bound = int(np.max(row))
    return math.ceil(Q(5*G*bound, denominator*nx**2*nz**2))


def strain(f, averaged):
    """Six physical entries of the total symmetric strain on one slab."""
    # Add S h to the derivative of the pure mean. The proposal includes d_*.
    v = f.G
    num = v.num.copy()
    den = v.den
    lift = (S0*(1-E*f.mid), -S0*E*f.rad)
    mult = math.lcm(den, *(x.denominator for x in lift))
    num *= mult//den
    for j, x in enumerate(lift):
        num[0,1,0,j] += int(x*mult)
    if averaged:
        num = num[:, :, :f.h.nz].copy()
    a = np.stack([2*num[i,i] for i in range(3)]+
                 [num[i,j]+num[j,i] for i,j in ((0,1),(0,2),(1,2))])
    return Ray(a, 2*mult)


def strain_grid(f, high_resolution=False):
    averaged = f.l >= 4 or f.r <= -4
    raw = strain(f, averaged)
    sx = 1 if averaged else f.h.nx
    a, exact, den = coefs(raw, sx, f.h.nz)
    nx = 4 if averaged else (128 if high_resolution else 64)
    nz = 256 if high_resolution else 128
    error = bilinear_error(exact, den, nx, nz, False) + 12
    # When the harmonic is constant in X all rows of the X grid are identical.
    val = grid_eval(a, nx, nz)
    values = np.moveaxis(val, 1, 0).reshape(6, -1)
    return values, error


def positive(grid, error, xyzt):
    """Exact leading principal minors after subtracting a scalar allowance."""
    diag = [Q(v)*G for v in xyzt]
    require(all(v.denominator == 1 for v in diag), "dyadic strain row")
    x,y,z,s = map(int, diag)
    a,b,c,d,e,f = grid
    a = a + x - error
    b = b + y - error
    c = c + z - error
    d = d - s
    require(all(np.max(np.abs(v)) <= 2**19 for v in (a,b,c,d,e,f)),
            "integer determinant range")
    return (np.min(a)>0 and np.min(a*b-d*d)>0 and
            np.min(a*b*c + 2*d*e*f - c*d*d - a*f*f - b*e*e)>0)


def scalar_bounds(f):
    u, d = controls(f.U)
    g, e = controls(dY(f.U, f.rad))
    return (Q(int(np.min(u)), d), Q(int(np.max(u)), d),
            Q(int(np.max(abs(g))), e))


def fluctuating(f):
    vec = f.V.num.copy()
    grad = f.G.num.copy()
    vec[:,0] = 0
    grad[:,:,0] = 0
    return (Ray(vec[:1], f.V.den), Ray(vec[1:], f.V.den),
            Ray(grad[0,0], f.G.den), Ray(grad, f.G.den))


def size_grid(f, raw, high_resolution=False):
    a, exact, den = coefs(raw, f.h.nx, f.h.nz)
    nx = 64 if high_resolution else 32
    nz = 128 if high_resolution else 64
    # The derivative and field components are treated as one Euclidean vector.
    error = bilinear_error(exact, den, nx, nz) + 12
    val = grid_eval(a, nx, nz)
    require(np.max(np.abs(val)) <= 2050*G, "field norm range")
    square = int(np.max(np.sum(val*val, axis=1)))
    return Q(error + math.isqrt(square)+1, G)


def load_rows(path=TABLE):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line or line[0] == "#":
            continue
        r = tuple(Q(a) for a in line.split())
        require(len(r)==13 and all((4*x).denominator==1 for x in r),
                "quarter-integer data")
        rows.append(r)
    require(rows[0][0]==-10 and rows[-1][1]==6 and
            all(r[1]==s[0] for r,s in zip(rows, rows[1:])), "interval union")
    for row in rows:
        l,r,x,y,z,s,A,B,D,H,UL,UR,DU=row
        require(l<r and min(x,y,z,A,B,D,H,DU)>=0 and
                not any(l<t<r for t in (-4,Q(-3,2),0,Q(3,2),4)),
                "energy region")
        if 4>=max(abs(l),abs(r))>Q(3,2):
            require(0<UL<=UR if l>0 else UL<=UR<0, "transport sign")
    return rows


def covered(path):
    p, c, s, bits = read_dyadic(path)
    require((A0, B0, E, S0)==(Q(403,512),Q(3,2),Q(3,22),210),
            "profile constants")
    for f in slabs(p, c, s, bits):
        if f.r <= -10 or f.l >= 6:
            continue
        yield f


def verify(path, table=TABLE):
    print("Input", path, "sha256", hashlib.sha256(Path(path).read_bytes()).hexdigest())
    print("Table", table, "sha256", hashlib.sha256(Path(table).read_bytes()).hexdigest())
    rows = load_rows(table)
    count = 0
    for f, row in zip(covered(path), rows, strict=True):
        l,r,x,y,z,s,A,B,D,H,UL,UR,DU = row
        require((f.l,f.r)==(l,r), f"slab endpoints {l} {r}")
        high = max(abs(l),abs(r)) <= Q(3,2)
        grid, error = strain_grid(f, high_resolution=high)
        require(positive(grid,error,(x,y,z,s)), f"strain {l} {r}")
        count += 1
        msg = f"[{l},{r}]  strain passed, grid plus interpolation error <= {error}/512"
        if Q(3,2)<max(abs(l),abs(r))<=4:
            lo, hi, dp = scalar_bounds(f)
            require(UL<=lo and hi<=UR and dp<=DU, f"axial mean {l} {r}")
            vals = [size_grid(f,v) for v in fluctuating(f)]
            require(all(v<=u for v,u in zip(vals,(A,B,D,H))), f"fluctuations {l} {r}")
            msg += "  transport and fluctuation bounds passed"
        print(msg, flush=True)
    print(f"Verified {count} compact coefficient rows by integer comparisons.")


def propose(path, initial, destination):
    """Untrusted initialization from a low-mode pilot. All rows rechecked later."""
    seed = np.loadtxt(initial)
    with open(destination,"w") as out:
        print("# l r x y z s axial transverse axial_derivative gradient U_L U_R abs_dU",file=out)
        for f, trial in zip(covered(path), seed, strict=True):
            l,r = f.l,f.r
            require((l,r)==tuple(trial[:2]), f"proposal mesh {l} {r}")
            top = max(abs(l),abs(r))
            grid, error = strain_grid(f, high_resolution=(top<=Q(3,2)))
            x,y,z,s = map(round,trial[2:6])
            # The first few outer panels have a strong pure shear.
            if l == -10:
                x,y,z,s = 18,18,7,234
            if l == -8:
                x,y,z,s = 17,14,9,214
            def candidate(j):
                return [max(Q(1),v+Q(j,4)) for v in (x,y,z)] + [Q(s)]
            lo, hi = -1000, 1000
            while hi-lo > 1:
                mid = (hi+lo)//2
                if positive(grid,error,candidate(mid)):
                    hi = mid
                else:
                    lo = mid
            strain_row = candidate(hi+6)
            require(positive(grid,error,strain_row), "strain proposal")
            terms = [Q(0)]*7
            if Q(3,2)<top<=4:
                u,v,d = scalar_bounds(f)
                field = [size_grid(f,z) for z in fluctuating(f)]
                terms = [Q(math.ceil(v*4)+1,4) for v in field]
                terms += [Q(math.floor(u)-2), Q(math.ceil(v)+2), Q(math.ceil(d)+2)]
            row = [l,r,*strain_row,*terms]
            print(" ".join(f"{float(x):g}" for x in row),file=out,flush=True)
            print(f"[{l},{r}] err={error/512:.3g} "
                  +" ".join(f"{float(x):g}" for x in row[2:]),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("--table",type=Path,default=TABLE)
    parser.add_argument("--propose-from",type=Path)
    args=parser.parse_args()
    if args.propose_from:
        propose(args.profile,args.propose_from,args.table)
    else:
        verify(args.profile,args.table)
