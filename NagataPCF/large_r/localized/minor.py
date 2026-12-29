"""Piecewise lower potentials. The motivating inequalities are in inverse.md."""
from functools import lru_cache
from fractions import Fraction as Q
from math import ceil,floor
from .envelope import POINTS,MINOR,OUTER


@lru_cache(None)
def cut(j,m,n,anti=False):
    """Lower coefficients on a single interval.

    For the finite check we can use the central frequencies. A slack of
    at least .01 is left before the final matrix comparison.
    """
    a=27/32 if j<6 else 3/4
    if j<len(MINOR):
        x,y,z,s=map(float,MINOR[j])
    else:
        s=82.5
        x=y=z=ceil(4*OUTER[j-6,3])/4
    if j<6:
        return a,x,y,z,s,0.,0.
    A,B,D,G=map(float,OUTER[j-6])
    if m==0:
        return a,x,y,z,s,-(ceil(G/2)+1)/4,0.
    assert 6<=j<10
    p=.75*m
    K=p*p+(1.5*n)**2
    k=K**.5
    tor=not n and (m+int(anti))%2==1
    r=0. if tor else 1./k
    t0=(float(POINTS[j])-1.5)/2
    def chi(t):
        return t*t*(1.5-t)
    def slope(t):
        return 1.5*t*(1.-t)
    lam,loss=1.e6,0.
    for i in range(16):
        l=t0+i/64
        h=l+1/64
        c=chi(h)
        d=max(slope(l),slope(h))
        dd=max(abs(.75-1.5*l),abs(.75-1.5*h))
        U=165*(1.5+2*l)-85.5
        w=(c+r*d)/p
        m0=chi(l)*(U-A-D/.74)
        x0=(A+D/.74)*d/(.74 if anti else 1.48)
        q=G/8+(2*G+8*B*B)*w*w
        t=4*((2*d+r*dd)/p)**2
        lam=min(lam,m0-x0-82.5*c/p-q-t)
        loss=max(loss,(max(0.,.75-1.5*l)*(U+330/64)+495*d)/(2*K))
    return a,x,y,z,s,(floor(4*lam)-1)/4,(ceil(4*loss)+1)/4 if not tor else 0.


def radius(j,m,n,anti=False):
    a,x,y,z,s,t,g=cut(j,m,n,anti)
    K=(.75*m)**2+(1.5*n)**2
    return max(x+s,y+s+g,z)-t-a*K


def needed(m,n,anti=False):
    return any(radius(j,m,n,anti)>0 for j in range(10 if m else 16))
