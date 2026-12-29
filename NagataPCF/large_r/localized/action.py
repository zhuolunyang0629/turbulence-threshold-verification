"""Matrix-free numerical action and adjoint in real coordinates."""
import numpy as np


def forward(h,v):
    return (h.X.T@v.T.reshape(-1,h.nx,h.nz))@h.Z


def backward(h,v):
    return ((h.X@v)@h.Z.T).reshape(len(v),-1).T/(h.Qx*h.Qz)


def pair(e,u,i,j):
    g=e.g
    h=e.h
    a=np.zeros((h.c,len(e.y)))
    for s,k,x,z,t in h.texture[i]:
        _,_,m,n,w=h.grad((s,k,x,z,t),j)
        B=g.D[s] if j==1 else g.B[s]
        a[h.coord(m,n)]+=w[:,None]*(u[k]@B.T)
    return forward(h,a)


def tensor(e,x,S):
    V=e.velocity(x)
    V[0,0]+=S*e.y
    return [forward(e.h,v) for v in V]


def action(e,u,V,A=False):
    h=e.h
    g=e.g
    f=np.einsum('ipq,iq->ip',e.stiff,u)
    if A:
        b=[np.zeros_like(V[0]) for _ in range(3)]
        for i in range(3):
            for j in range(i,3):
                z=pair(e,u,i,j)
                z+=pair(e,u,j,i) if i!=j else z
                b[i]-=z*V[j]
                if i!=j:
                    b[j]-=z*V[i]
        for i,parts in enumerate(h.texture):
            v=backward(h,b[i])
            for s,k,m,n,w in parts:
                f[k]+=w[:,None]*(v[h.coord(m,n)]@(g.w[:,None]*g.B[s]))
    else:
        W=[forward(h,v) for v in h.velocity(g.fields(u))]
        for i in range(3):
            for j in range(i,3):
                v=backward(h,V[i]*W[j]+V[j]*W[i])
                for a,b in ([(i,j)] if i==j else [(i,j),(j,i)]):
                    for T in h.texture[a]:
                        s,k,m,n,w=h.grad(T,b)
                        B=g.D[s] if b==1 else g.B[s]
                        f[k]-=w[:,None]*(v[h.coord(m,n)]@(g.w[:,None]*B))
    return f


class Linear:
    def __init__(self,d,x,S):
        self.d=d
        self.v=[tensor(e,x[sl],S) for sl,e in d.elements]

    def apply(self,b,A=False):
        y=np.zeros_like(b)
        for (sl,e),V in zip(self.d.elements,self.v):
            y[sl]+=e.restrict(action(e,e.local(b[sl]),V,A))
        return y
