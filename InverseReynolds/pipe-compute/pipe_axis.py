"""The regular-axis slab. All operations on polynomial coefficients are exact."""
from pipe_weak import *
from itertools import product

def waves(k):
    if k==0:return [(0,2)]
    if k>0:return [(k,1),(-k,1)]
    return [(-k,-1j),(k,1j)]

@lru_cache(None)
def triple(k,l,m):
    u=sum(x*y*z for (a,x),(b,y),(c,z) in product(waves(k),waves(l),waves(m)) if a+b+c==0)
    check(u.imag==0 and u.real==int(u.real),'angular triple')
    return int(u.real)

def axis_field(f):
    U,V=common(f.U.pad(f.V.num.shape[-1]),f.V)[0]
    den=lcm(f.U.den,f.V.den)
    V=V.copy()
    V[0,0]=U
    return Ray(V,den)

def stress(f,g,t):
    """Return <T_ij φ_k> in ordinary Legendre coefficients."""
    v=f if g is None else g
    H=axis_field(f)
    K=H if g is None else axis_field(g)
    n=H.num.shape[-1]
    tri,d=gaunt(n,n)
    part=2*np.arange(2*n-1)+1
    quad=np.zeros((3,3,t.c,2*n-1),dtype=object)
    m=signed_index(np.arange(f.h.nx))
    q=signed_index(np.arange(t.nx))
    table=np.array([[[triple(int(a),int(b),int(c)) for b in m] for c in m] for a in q],dtype=object)
    for i in range(3):
        for j in range(f.h.c):
            left=H.num[i,j]
            if not np.any(left):continue
            uv=K.num@(tri@left)
            for r in range(3):
                quad[i,r]+=table[:,:,j]@uv[r]
    if g is not None:
        quad+=quad.swapaxes(0,1).copy()
    quad=Ray(quad*part.astype(object),8*d*H.den*K.den)
    lin=np.zeros_like(quad.num)
    lin[:,:,:f.h.c,:n]=v.G.num
    lin[:,:,0]*=2
    return Ray(lin,2*v.G.den)-quad

def exact_sum(x):
    z=sum(x.flat,0)
    check(type(z)==int,'integer sum')
    return z

def primitive(c,rad):
    n=c.num.shape[-1]
    w=np.zeros((n,n+1),dtype=object)
    w[0,0]=rad
    for j in range(n):
        w[j,j+1]=-rad/(2*j+1)
        if j:w[j,j-1]=rad/(2*j+1)
    return c.transform(integral_table(w))

def right_values(c):
    return c.num.sum(axis=-1)

def decompose(f,g,t):
    """Return the raw scalar force coefficients and a weighted axis penalty."""
    T=stress(f,g,t)
    n=T.num.shape[-1]
    # Removing this constant makes T_01 / J a polynomial on all nonconstant harmonics.
    a=right_values(T[0,1])
    a[0]=0
    T.num[0,1,:,0]-=a
    check(np.array_equal(right_values(T[1,1]),right_values(T[2,2])),
          'angular regularity')
    nu=np.where(t.m==0,1,2).astype(object)
    penalty=Q(exact_sum(a*a*nu),T.den**2)*(f.r-f.l)*(1-E*f.l)/2
    rows=[]
    D=22*unit(t)**3
    for i,j,s,dy,q,k,m,z,w in pol_gradient(t):
        check(np.all(z==0),'nonconstant angular phase at axis')
        if q==2:
            if i==2 and j==2:continue
            if i==1 and j==1:
                R=jdivide(T[i,j]-T[2,2],f.l,f.r)
            else:
                check((i,j)==(0,1),'unknown singular term')
                R=None
        elif q==1:
            R=T[i,j]
        else:
            R=jtimes(T[i,j],f.l,f.r)
        # For T_01 the selected test may differ by x sign. Use its angular row.
        idx=t.coord(m,z)
        if q==2 and (i,j)==(0,1):
            R=jdivide(T[i,j,idx],f.l,f.r)
        else:
            R=R[idx]
        rows.append((int(s==2)+dy,k,R.pad(n+1),w))
    R=jtimes(T[0,1,0:1],f.l,f.r)
    rows.append((1,np.array([0]),R,np.array([D],dtype=object)))
    den=lcm(*(u.den for j,k,u,w in rows))
    c=np.zeros((3,t.c,n+1),dtype=object)
    for j,k,u,w in rows:
        c[j,k]+=u.num*(w*(den//u.den))[:,None]
    return Ray(c,den*D),penalty,Ray(a,T.den)

def projection(f,C,t,K):
    sh=TestShapes(f,K)
    M=moments(C)
    rows=[]
    n=M.num.shape[-1]
    for pol in (False,True):
        k=np.flatnonzero(t.pol==pol)
        for ell in range(2+int(pol)):
            key=(1 if ell<2 else 2) if pol else 0
            B,d=sh.get(key,int(ell>0),0,n)
            rows.append((k,multiply(M.num[ell,k],B),M.den*d))
    return combine(rows,t.c,K).times(f.r-f.l)

def interior(f,C,t):
    n=C.num.shape[-1]
    A=primitive(C[0],f.rad)
    B=C[1].pad(n+1)+A
    D=primitive(B,f.rad)
    H=C[2].pad(n+2)+D
    (x,y),den=common(B.pad(n+2),H)
    force=Ray(np.where(t.pol[:,None],y,x),den)
    # A multiple of J paired with ψ'' is a pure lower endpoint term:
    # integral J ψ'' = -J_left ψ'(left) - epsilon ψ(left).
    pressure=Ray(np.where(t.pol,force.num[:,0],0).astype(object),den).times(1/(1-E*f.mid))
    Jpart=jtimes(Ray(pressure.num[:,None],pressure.den),f.l,f.r).pad(n+2)
    force=force-Jpart
    check(not np.any(right_values(force)),'axis endpoint force')
    z=jdivide(force,f.l,f.r).pad(n+2)
    z=moments(z)
    v=(z.num*force.num).sum(axis=1)
    check(np.all(v>=0),'weighted axis mass')
    mass=Ray(v,z.den*force.den).times(f.r-f.l)
    left=endpoint(A,-1)-pressure.times(E)
    tilt=endpoint(D,-1)-pressure.times(1-E*f.l)
    tilt.num[~t.pol]=0
    return raystack((left,tilt),axis=1),mass

class Axis:
    def __init__(self,f,g=None):
        check(f.axis and f.h.N==0,'axis slab')
        self.h=t=Angles(int(2*f.h.M),0,A,B)
        self.K=K=2*f.e.L+16
        self.force,self.penalty,removed=decompose(f,g,t)
        self.raw=projection(f,self.force,t,K)
        # For the finite refinement only, add back the discarded constant
        # on clamped tests. The certified bound handles it by Cauchy-Schwarz.
        v=trial_tables(f.rad,K)
        b=v[2,0].num.copy()
        b[2:4]=0
        w=v[2,1].num.copy()
        w[2:4]=0
        u=jdivide(Ray(b,v[2,0].den),f.l,f.r).times(E).pad(K+4)+Ray(w,v[2,1].den)
        factor=removed.num[t.coord(-t.m,0)]*(-t.m).astype(object)*t.pol.astype(object)
        extra=Ray(factor[:,None]*u.num[None,:,0],u.den*removed.den).times(A0*(f.r-f.l))
        self.raw=self.raw+extra
        self.left,self.mass=interior(f,self.force,t)

def test_axis(path,wpath=None):
    from pipe_linear import base_field,element_force
    p,c,s,bits=read_dyadic(path)
    x=floating(p,c,s,bits)
    sl,e=p.elements[-1]
    f=Slab(e,c[sl],s,bits)
    if wpath:
        _,w,t,q=read_dyadic(wpath)
        z=np.ldexp(np.asarray(w,float),-q)/raw_weight(p)
        g=Slab(e,w[sl],-(1<<q),q,base=False)
        u=element_force(e,z[sl],SHEAR,base=base_field(e,x[sl],SHEAR),speed=-1.)
    else:
        g=None
        u=element_force(e,x[sl],SHEAR)
    b=Axis(f,g)
    r=e.restrict(low_matrix(b,e))
    print('axis norm',la.norm(u),'difference',la.norm(r-u),
          'penalty',float(b.penalty)**.5,'mass',np.sqrt(b.mass.decimal().sum()),
          'bits',b.raw.den.bit_length(),flush=True)
if __name__=='__main__':test_axis(*sys.argv[1:])
