"""Exact rational fluxes for the comparison field in the upper half-channel.
No floating point enters the inner products. The inputs are exact dyadics.
"""
from math import lcm
from functools import lru_cache
from fractions import Fraction as Q
import numpy as np
from large_r.localized.rational import profile, raw_texture, weights, unit
from large_r.localized.residual import Velocity
from src.rig.energy import check

@lru_cache(None)
def integrals(n):
    """Integer tables for average(L_i L_j L_k), and common denominator.
    L_i are Legendre polynomials on [-1,1]. Construct through the recurrence.
    """
    polys = [[Q(1)], [Q(0),Q(1)]]
    for i in range(1,n-1):
        polys.append([((2*i+1)*x-i*y)/(i+1)
            for x,y in zip([Q(0)]+polys[-1],polys[-2]+[Q(0)]*2)])
    common = lcm(*(a.denominator for row in polys for a in row))
    a = np.zeros((n,n),dtype=object)
    for j,row in enumerate(polys):
        a[j,:j+1] = [int(x*common) for x in row]
    b = lcm(*range(1,3*n+1,2))
    moment = np.array([b//(j+1) if j%2==0 else 0 for j in range(3*n)],dtype=object)
    mono = np.empty((n,n,n),dtype=object)
    for j in range(n):
        for k in range(n):
            mono[j,k] = moment[j+k:j+k+n]
    table = (a @ (a @ mono @ a.T).reshape(n,-1)).reshape(n,n,n)
    den = b*common**3
    for j in range(n):
        for k in range(n):
            check(table[0,j,k]*(2*j+1)==den*int(j==k),'Legendre mass')
    return table,den

def transport():
    d,r,S = profile()
    flux,work = [Q(0),Q(0)],[Q(0),Q(0)]
    amp = Q(0)
    for sl,e in d.elements:
        v = Velocity(e,e.local(r[sl]),S)
        h = e.h
        _,nu = weights(h)
        n = int(e.L)+4
        T,b = integrals(n)
        # Derivative of the horizontal mean, common denominator v.den.
        derivative = v.p[3][0].copy()
        derivative[0] += S*v.den
        M = (derivative @ T.reshape(n,-1)).reshape(n,n)
        components = []
        for parts in raw_texture(h):
            a = np.zeros_like(v.p[0])
            for s,ids,x,z,w in parts:
                a[h.coord(x,z)] += v.p[s][ids]*w[:,None]
            a[0] = 0
            components.append(a)
        den = 4*b*(unit(h)**2*v.den)**2
        fac = Q(float(e.r-e.l))/den
        for j,keep in enumerate([h.m==0,h.m!=0]):
            A = components[0][keep]
            B = components[1][keep]*(4//nu[keep,None])
            product = A.T @ B
            flux[j] -= fac*int(np.sum(product*T[0]))
            work[j] -= fac*int(np.sum(product*M))/v.den
        for a in components:
            amp += fac*int(np.sum(a*a*(4//nu[:,None])*np.diag(T[0])))
    for value,lo,hi in zip(flux+work,['88.065','-2.578','6617','-118'],
                                      ['88.066','-2.577','6618','-117']):
        check(type(value) is Q and Q(lo)<value<Q(hi),'rational transport comparison')
    check(type(amp) is Q and amp<40**2,'fluctuation norm')
    print("Exact comparisons passed. Decimal diagnostics:")
    print("Fluxes:",*map(float,flux))
    print("Mean shear work:",*map(float,work))
    print("Squared fluctuation norm:",float(amp))
    return flux,work,amp

if __name__=='__main__':
    transport()
