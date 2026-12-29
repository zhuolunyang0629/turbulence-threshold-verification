"""Velocity and strain on individual spectral elements, in Bernstein form."""
from functools import lru_cache
from math import comb
import numpy as np
from src.rig.energy import check
from src.rig.roll import inflate
from .rational import (profile,CORE,basis,integers,multiply,UNIT,raw_texture,
                       differentiate,unit)


@lru_cache(None)
def elevate(n):
    """P_j(2t-1) in Bernstein degree n, denominator binomial(n,k) in slot k."""
    t=np.zeros((n+1,n+1),dtype=object)
    for j in range(n+1):
        for k in range(n+1):
            t[j,k]=sum((-1)**(j-l)*comb(j,l)**2*comb(n-j,k-l)
                       for l in range(max(0,k+j-n),min(j,k)+1))
    return t,np.array([comb(n,k) for k in range(n+1)],dtype=object)


def exact_fields(e,c,C=85.5):
    """Integer Bernstein arrays for W+C e_x and grad W, common denominator."""
    h=e.h
    B,b=basis(e.rad,e.L)
    A,w=elevate(e.L+3)
    T=[multiply(integers(c),t@A) for t in B]
    out=np.zeros((4,3,h.c,e.L+4),dtype=object)
    D=unit(h)
    for i,parts in enumerate(raw_texture(h)):
        for term in parts:
            v,k,x,z,f=term
            out[0,i,h.coord(x,z)]+=D*f[:,None]*T[v][k]
            for j in range(3):
                t,k,m,n,F=differentiate(term,j,h)
                out[j+1,i,h.coord(m,n)]+=F[:,None]*T[t+3*(j==1)][k]
    den=D**3*UNIT*b*w
    check(2*C==int(2*C),'offset')
    out[0,0,0]+=int(2*C)*(den//2)
    return out,den


def controls(e,c,C=85.5):
    x,den=exact_fields(e,c,C)
    return np.asarray(x,float)/np.asarray(den,float)


def sizes(C):
    # Euclidean length of the vector of coefficient absolute sums.
    a=np.sum(abs(C),axis=-2)
    return float(np.sqrt(np.max(np.sum(a.reshape(-1,a.shape[-1])**2,axis=0))))


def bounds(C):
    return np.array([sizes(z) for z in (C[0,0],C[0,1:],C[1,0],C[1:])])


def export(path,file=CORE):
    d,raw,S=profile(file)
    out={}
    for j,(sl,e) in enumerate(d.elements):
        c=controls(e,e.local(raw[sl]))
        print(e.l,np.round(bounds(c),6))
        out[str(j)]=c
    np.savez(path,**out)


# (A,B,C,s) denotes the strain minorant -A u^2-B v^2-C w^2+2s u v.
MINOR=np.array([
    [81,24,60,26],[77,29,58,36],[73,45,49,52],[69,58,34,60],
    [64,64,20,61],[40,40,13,80],[28,23,15,81],[20,8,20,81],
    [19,5,20,80],[17,6,17,79],[12,5,13,82],[9,5,10,82]],float)

# From Y=1.5 onward, bounds on |F_x|, |F_transverse|, |d_X F_x|,
# |grad F|, with F=V-(165Y-85.5)e_x. The Y index is from POINTS.
POINTS=np.array([0,.25,.5,.75,1,1.25,1.5,2,2.5,3,3.5,4,5,6,7,8,10,12,14,16,
                 18,20,22,24,26],float)
OUTER=np.array([
    [28,3.1,.91,65],[28.1,1.4,.16,45],[25.5,.82,.028,37],
    [20,.47,.007,31],[14,.27,.005,23],[9.3,.15,.003,16],
    [3.6,.043,.0006,6.5],[1.3,.012,.00014,2.3],
    [.41,.0032,.00003,.76],[.14,.00082,.00001,.24],
    [.023,.000053,.000001,.02],[.014,.000004,.000001,.0015],
    [.013,.000001,.000001,.00011],[.013,.000001,.000001,.000008],
    *[[.013,.000001,.000001,.000001]]*4],float)


@lru_cache(None)
def trigonometric(m,n):
    from src.rig.fixed import cosine
    from .angles import signed_index
    check(n>=4 and n&(n-1)==0,'trigonometric grid')
    t=np.array([cosine(n,j)[0]/2**160 for j in range(n)])
    i=signed_index(np.arange(2*m+1))
    j=abs(i)[:,None]*np.arange(n)-(i<0)[:,None]*(n//4)
    return t[j%n]


def angular(e,c,p,x=64,z=128,S=165):
    """Positive definite Sylvester checks on the grid with interpolation loss."""
    from src.rig.roll import dot
    h=e.h
    G=c[1:]
    m2=(np.repeat((np.arange(h.nx)+1)//2,h.nz)**2)
    n2=(np.tile((np.arange(h.nz)+1)//2,h.nx)**2)
    mx=sizes(G*m2[None,None,:,None])
    mz=sizes(G*n2[None,None,:,None])
    # pi^2/2 < 5. Covers linear interpolation of both angles.
    D=5*(mx/x**2+mz/z**2)+.00001
    check(np.isfinite(D) and D<2,'interpolation')
    t=G.transpose(3,0,1,2).reshape(-1,h.nx,h.nz)
    V=dot(dot(trigonometric(h.M,x).T,t),trigonometric(h.N,z))
    V=V.reshape(-1,3,3,x,z)
    a,b,g,s=p
    u=V[:,0,0]+a-D
    v=V[:,1,1]+b-D
    w=V[:,2,2]+g-D
    r=.5*(V[:,0,1]+V[:,1,0]+S)-s
    j=.5*(V[:,0,2]+V[:,2,0])
    k=.5*(V[:,1,2]+V[:,2,1])
    m=u*v-r*r
    det=m*w-v*j*j-u*k*k+2*r*j*k
    check(np.min(u)>1.e-6 and np.min(m)>1.e-5 and np.min(det)>.001,
          'strain minorant')
    return D,float(np.min(det))


def verify(path=CORE):
    d,x,S=profile(path)
    check(np.array_equal(d.points,POINTS) and S==165,'envelope mesh')
    for j,(sl,e) in enumerate(d.elements):
        C=controls(e,e.local(x[sl]))
        check(sizes(C)<1000,'coefficient sizes')
        if j<len(MINOR):
            D,r=angular(e,C,MINOR[j])
            print('Y %g interpolation %.5g min determinant %.5g'%(e.l,D,r))
        if j>=6:
            v=bounds(C)
            check(np.all(v+1.e-10<OUTER[j-6]),'exterior envelope')
    print('exterior boxes',len(OUTER))


if __name__=='__main__':
    verify()
