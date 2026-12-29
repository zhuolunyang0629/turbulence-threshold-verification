"""Finite compact-energy observations for the elevenfold annular wave.

Exact rational inequalities for the angular and radial tails. The finite
Gram comparisons use binary64 ball arithmetic from the localized PCF project.
Only the proposed P arrays are retained. A replay computes fresh factors and
checks them, without trusting the eigensolver, the factors or an old transcript.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from math import isqrt
from pathlib import Path
from time import monotonic
import numpy as np
import scipy.linalg as la

from compact_envelopes import TABLE, load_rows, require
from pipe_profile import A0, B0, E
from large_r.localized.rational import basis
from src.rig.roll import Ball, U, dot, inflate, norm

GAMMA = Q(1,16)
BETA = 1000
MARGIN = 2.**-17


@dataclass
class Block:
    m: int
    n: int
    keys: list
    P: np.ndarray
    eigen: np.ndarray
    extra: bool = False


def lower_sqrt(q):
    """An exact rational lower bound on a nonnegative square root."""
    scale = 1 << 40
    require(q >= 0, "square root domain")
    return Q(isqrt((q.numerator * scale**2)//q.denominator), scale)


@lru_cache(None)
def transition(l,r):
    t0 = (min(abs(l),abs(r))*2-3)/5
    t1 = (max(abs(l),abs(r))*2-3)/5
    require(0<=t0<=t1<=1, "transition range")
    t = min(t1,max(t0,Q(1,2)))
    return (t0*t0*(Q(3,2)-t0),t1*t1*(Q(3,2)-t1),
            Q(6,5)*t*(1-t),Q(12,25)*max(abs(1-2*t0),abs(1-2*t1)))


@lru_cache(None)
def cut(m,n,row):
    """Exact lower form in the three flat Piola velocity components."""
    l,r,x,y,z,s,A,B,D,G,UL,UR,DU = row
    p,q = A0*m,B0*n
    h0,h1 = 1-r*E,1-l*E
    require(0<h0<h1, "positive cylindrical radius")
    top = max(abs(l),abs(r))
    gain = loss = Q(0)
    if top>4:
        require(not m, "outer compact mean only")
        gain = -Q(1,500)
        alpha = Q(15,16)-GAMMA
    elif top>Q(3,2):
        alpha = 1-Q(3,32)-GAMMA
        gain = -G/8
        if m:
            c0,c1,d,e = transition(l,r)
            no_radial = n==0 and m%2
            k = lower_sqrt(p*p+(q/h1)**2)
            k0 = min(2*A0,lower_sqrt(A0**2+(B0/h1)**2))
            require(k>0 and k0>0, "positive horizontal gaps")
            fac = Q(0) if no_radial else 1/k
            zeta = (c1+fac*d)/p
            delta = (d*(2+3*E*fac/h0)+e*fac)/p
            G1 = UL if l>0 else -UR
            G2 = UR if l>0 else -UL
            require(0<G1<=G2, "signed mean velocity")
            gain += c0*G1-(A+D/A0)*(c1+d/k0)
            gain -= DU*c1/(2*p)+(2*G+8*B**2)*zeta**2+4*delta**2
            loss = fac**2*(G2*(e+d*E/h0)+3*DU*d)/2
    else:
        alpha = 1-GAMMA
    if not m and not n:
        require(gain<=x, "pure mean coefficient")
        return (alpha*h0,Q(0),Q(0),(gain-x)*h1,Q(0),Q(0),Q(0))
    theta = Q(1,16)
    dx = dy = alpha*(1-theta)/h1
    dz = alpha*h0
    F = alpha*(p*p+(max(Q(0),q-E)/h1)**2)
    Delta = alpha*(1/theta-1)*(E/h0)**2
    cross = s*(1/h0+1/h1)/2
    diff = abs(s)*(1/h0-1/h1)/2
    def denom(t):
        return min(t/h1,t/h0)
    mx = denom(gain-x+F-Delta)-diff
    my = denom(gain-y+F-loss-Delta)-diff
    mz = min((gain-z+F)*h0,(gain-z+F)*h1)
    return dx,dy,dz,mx,my,mz,cross


def worst(c):
    dx,dy,dz,mx,my,mz,s = c
    require(dx>0 and ((dy>0 and dz>0) or (dy==dz==0 and my==mz==s==0)),
            "radial derivative coefficients")
    return max(Q(0),(abs(s)-mx)/dx,
               (abs(s)-my)/dy if dy else Q(0),-mz/dz if dz else Q(0))


def active_rows(m, rows):
    return [r for r in rows if not m or (r[0]>=-4 and r[1]<=4)]


def orders_and_modes(rows):
    """Monotone sectors: mean; n=0 even/odd waves; n>=1 waves."""
    orders = {}
    for row in rows:
        l,r = row[:2]
        cases = [(0,0),(0,1)]
        if l>=-4 and r<=4:
            cases += [(1,0),(2,0),(1,1)]
        mu = max(worst(cut(m,n,row)) for m,n in cases)
        order = next(j for j in range(4,64)
                     if 2*j*(j+1)>mu*(r-l)**2)
        orders[l,r] = order
    def needed(m,n):
        return any(worst(cut(m,n,row))>0 for row in active_rows(m,rows))
    modes = []
    # The three final tests and monotonicity rule out all m>=40.
    require(not needed(40,0) and not needed(41,0) and not needed(40,1),
            "unseen axial modes")
    for m in range(40):
        if needed(m,0):
            modes.append((m,0))
        for n in range(1,51):
            if not needed(m,n):
                break
            modes.append((m,n))
        else:
            raise ArithmeticError(f"unseen azimuthal modes at m={m}")
    return orders, modes


def fraction_float(a):
    """An individually checked binary64 enclosure of a rational coefficient."""
    x = float(a)
    if x == 0:
        require(a==0, "zero rational enclosure")
    else:
        require(abs(Q(x)-a) <= abs(Q(x))/2**52, "rational enclosure")
    return Ball(x,2*U*abs(x))


@lru_cache(None)
def gram(rad, order):
    """Enclosures for the two projected matrices and untrusted proposal metric."""
    R,den = basis(float(rad),order)
    require(Q(float(rad))==rad and Q(1,32)<=rad<=4 and order<64,
            "exact slab radius")
    require(0<den<2**200 and np.max(abs(R))<2**200, "shape range")
    N = order+4
    r = float(rad)
    scal = np.r_[np.ones(4),np.full(order,np.sqrt(r))]
    val = np.asarray(R,float)/den*scal[None,:,None]
    shapes = Ball(val,inflate(8*U*np.abs(val)))
    B,D = shapes[:3],shapes[3:]
    j = np.arange(N)
    xi = np.zeros((N,N))
    xi[j[:-1],j[1:]] = (j[:-1]+1)/(2*j[:-1]+1)
    xi[j[1:],j[:-1]] = j[1:]/(2*j[1:]+1)
    SD = D @ Ball(xi,3*U*np.abs(xi))
    w = 2*r/(2*j+1)
    keep = j<order
    def inner(A,C,a):
        weight = Ball(a,inflate(10*U*np.abs(a)))
        return (A*weight) @ Ball(C.x.T,C.r.T)
    matrices = {}
    for i in range(3):
        for k in range(3):
            low = inner(B[i],B[k],w*keep)
            d0 = inner(D[i],D[k],w*(j<=order))
            d1 = inner(SD[i],SD[k],w*keep)
            d2 = inner(B[i],B[k],w*keep*j*(j+1)/(r*r))
            # The last two entries serve only to propose measurements.
            M = (B.x[i]*w)@B.x[k].T
            E0 = (D.x[i]*w)@D.x[k].T
            matrices[i,k] = low, .5*(d0+d1+d2), M, E0
    return matrices


@lru_cache(None)
def components(m,n):
    """Flat velocity components, all multipliers divided by sqrt(den)."""
    signs = [m,-m] if m else [0]
    pol = [False,True] if n else [m!=0 and m%2==0]
    tags = [(mu,n,v) for v in pol for mu in signs]
    p,q = A0*m,B0*n
    den = p*p+q*q
    if not n and (not m or m%2):
        den = Q(1)
    parts = []
    for i,(mu,_,poloidal) in enumerate(tags):
        sg = 1 if mu>=0 else -1
        if poloidal:
            parts.append((i,1,1,den,mu))
            if m:
                parts.append((i,2,0,-sg*p,-mu))
            if n:
                parts.append((i,2,2,-(-1)**m*q,mu))
        elif n:
            parts.append((i,0,0,q,mu))
            if m:
                parts.append((i,0,2,(-1)**m*sg*p,-mu))
        elif not m:
            parts.append((i,0,0,Q(1),0))
        else:
            require(m%2==1, "angular polarization")
            parts.append((i,0,2,Q(1),mu))
    return tags,parts,den


def indexer(tags,l,r,J):
    for i,tag in enumerate(tags):
        for k in range(J+4):
            if k in (1,3) and not tag[2]:
                continue
            y = r if k in (2,3) else l
            if tag==(0,0,False) and y==0 and k<4:
                continue
            yield (tag,float(y),k if k<2 else k-2),i*(J+4)+k


def layout(m,n,rows,orders):
    tags,_,_ = components(m,n)
    keys = {}
    panels = []
    for row in active_rows(m,rows):
        l,r = row[:2]
        J = orders[l,r]
        selected = list(indexer(tags,l,r,J))
        idx = [keys.setdefault(k,len(keys)) for k,j in selected]
        loc = [j for k,j in selected]
        require(len(set(idx))==len(idx), "repeated local coordinate")
        panels.append((row,J,np.ix_(idx,idx),np.ix_(loc,loc)))
    return list(keys),panels


def panel(m,n,row,J):
    l,r = row[:2]
    coeff = cut(m,n,row)
    require(2*J*(J+1)>worst(coeff)*(r-l)**2,"Legendre tail")
    tags,parts,den = components(m,n)
    N = J+4
    g = gram((r-l)/2,J)
    size = N*len(tags)
    A,R,H,D = np.zeros((4,size,size))
    for i,a,c,w,p in parts:
        I = slice(i*N,(i+1)*N)
        for j,t,d,v,q in parts:
            if p!=q:
                continue
            K = slice(j*N,(j+1)*N)
            unit = w*v/den
            M,E0,T,F = g[a,t]
            if c==d:
                term = fraction_float(unit*coeff[c+3])*M + fraction_float(unit*coeff[c])*E0
                H[I,K] += float(unit)*T
                D[I,K] += float(unit)*F
            elif c+d==1:
                term = fraction_float(unit*coeff[6])*M
            else:
                continue
            A[I,K] += term.x
            R[I,K] += term.r+4*U*np.abs(A[I,K])
    return A,inflate(R,1000),H,D


def assemble(m,n,rows,orders):
    keys,panels = layout(m,n,rows,orders)
    size = len(keys)
    M = np.zeros((4,size,size))
    for row,J,out,loc in panels:
        for a,b in zip(M,panel(m,n,row,J)):
            a[out] += b[loc]
    if m==1 and n==0:
        i = keys.index(((-1,0,False),0.,0))
        M[0,i,i] += BETA
    M[1] = inflate(M[1]+8*U*(np.abs(M[0])+BETA*np.eye(size)),1000)
    return keys,M


def scales_and_matrix(A):
    # A positive power-of-two congruence improves the roundoff bound.
    s = np.maximum(0,np.ceil(.5*np.log2(np.maximum(1.,np.abs(np.diag(A)))/1024)))
    s = np.exp2(s.astype(int))
    require(np.all(np.isfinite(s)) and max(s)<=2**20 and
            np.all(np.frexp(s)[0]==.5), "binary matrix scaling")
    return s,(A/s[None,:])/s[:,None]


def propose(A,H,D,s):
    W = len(s)
    S = .5*(A+A.T)-3*MARGIN*np.diag(s*s)
    R = H+1.e-4*D
    u,v = la.eigh(S,R,subset_by_value=(-np.inf,0.),check_finite=False)
    P = np.ascontiguousarray(np.sqrt(-u)[:,None]*(v.T@R))
    return P,u


def verify_matrix(A,R,s,P):
    """Only explicit products enter the positive-definiteness check."""
    W = len(s)
    require(P.ndim==2 and P.shape[1]==W and P.shape[0]<=W and
            np.isfinite(P).all() and P.dtype==np.float64, "measurement matrix")
    H = P/s[None,:]
    require(W<=1500 and 1<=W and np.max(np.abs(H),initial=0.)<2**30 and
            np.all((H==0)|(np.abs(H)>1.e-250)) and np.array_equal(H*s[None,:],P),
            "exact measurement scaling")
    J = 2*MARGIN*np.eye(W)
    # This Cholesky call only proposes the square factor.
    L = np.linalg.cholesky(.5*(A+A.T)+H.T@H-J)
    Z = A + dot(H.T,H) - dot(L,L.T) - J
    norm_A = norm(Ball(A))
    norm_H, norm_L = norm(Ball(H)), norm(Ball(L))
    estimate = norm_A + norm_H*norm_H + norm_L*norm_L + W
    rounding = 16*W*U*estimate
    loss = float(inflate(norm(Ball(Z)) + norm(Ball(R)) + rounding,10000))
    require(np.isfinite(loss) and loss<MARGIN, f"Gram error {loss:.8g}")
    return loss


def upward_sqrt(q):
    """Round an exact positive square root upwards, with an exact check."""
    a = np.nextafter(np.sqrt(float(q)),np.inf)
    while Q(float(a))**2<q:
        a = np.nextafter(a,np.inf)
    require(np.isfinite(a) and Q(float(a))**2>=q, "trace rounding")
    return float(a)


def traces():
    yield Block(0,0,[((0,0,False),-10.,0),((0,0,False),6.,0)],
                np.diag([.25,.0625]),np.zeros(2),True)
    h0 = 1+10*E
    for n in range(1,41):
        q = Q(7500**2,n**3)
        keys = [((0,n,True),-10.,j) for j in (0,1)]
        P = np.diag([upward_sqrt(q*(n*B0/h0)**2),-upward_sqrt(q)])
        yield Block(0,n,keys,P,np.zeros(2),True)


def table_hash(table):
    return sha256(Path(table).read_bytes()).hexdigest()


def data_from_archive(path,table):
    with np.load(path,allow_pickle=False) as f:
        require(str(f["table"])==table_hash(table), "observation table hash")
        return {k:np.array(f[k],copy=True) for k in f.files if k!="table"}


def key(m,n):
    return f"p_{m}_{n}"


def load_blocks(path,table=TABLE):
    """Read archived proposals. Use certified_blocks(replay=path) for validation."""
    data = data_from_archive(path,table)
    rows = load_rows(table)
    orders,modes = orders_and_modes(rows)
    out = []
    for m,n in modes:
        keys,_ = layout(m,n,rows,orders)
        P = data.pop(key(m,n))
        require(P.ndim==2 and P.shape[1]==len(keys), "loaded observation keys")
        if len(P):
            out.append(Block(m,n,keys,P,np.zeros(len(P))))
    require(not data, "spurious observation blocks")
    return out+list(traces())


def certified_blocks(table=TABLE,archive=None,replay=None,verbose=True):
    start = monotonic()
    rows = load_rows(table)
    orders,modes = orders_and_modes(rows)
    if verbose:
        print("Table",table,"sha256",table_hash(table))
        print("Orders",list(orders.values()),"blocks",len(modes),flush=True)
    old = data_from_archive(replay,table) if replay else None
    data = {}
    result = []
    count = 0
    worst_loss = 0.
    for m,n in modes:
        keys,(A,R,H,D) = assemble(m,n,rows,orders)
        s,T = scales_and_matrix(A)
        if old is None:
            P,eigen = propose(A,H,D,s)
        else:
            P = old.pop(key(m,n))
            eigen = np.zeros(len(P))
        loss = verify_matrix(T,inflate(R/s[:,None]/s[None,:]),s,P)
        data[key(m,n)] = P
        worst_loss = max(worst_loss,loss)
        if len(P):
            result.append(Block(m,n,keys,P,eigen))
            count += len(P)
        if verbose:
            print(f"mode {m:2d} {n:2d}  size {len(keys):4d}  rows {len(P):3d}"
                  f"  bound {loss:.6g}  subtotal {count:5d}",flush=True)
    require(not old, "spurious archived measurements")
    if archive:
        np.savez_compressed(archive,table=table_hash(table),**data)
    extra = list(traces())
    count += sum(len(b.P) for b in extra)
    if verbose:
        print("Exterior trace rows",sum(len(b.P) for b in extra))
        print(f"Total {count} rows. Largest Gram error {worst_loss:.9g} < {MARGIN:.9g}.")
        print(f"Elapsed {monotonic()-start:.2f}s",flush=True)
    return result+extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table",type=Path,default=TABLE)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--replay",type=Path)
    args = parser.parse_args()
    certified_blocks(table=args.table,archive=args.archive,replay=args.replay)
