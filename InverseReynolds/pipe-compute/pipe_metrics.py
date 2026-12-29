"""Exact trial norms, speed trace and harmonic witnesses for the pipe seed.

The primal weight is W=max(1,J/(26/11)). Outer constant continuation of
the mean has zero derivative. Metrics of v-u_outer use zero continuation
of that difference. All interval quadratics are evaluated by integer sums.
"""
from pipe_balance import *
from functools import lru_cache

H0=Q(26,11)
POW=1<<128

def powers(l,r,j,phi=False,h0=H0):
    """Ordinary Legendre coefficients of J W^j, optionally times abs(phi)."""
    check(r<=-10 or l>=-10,'weight kink inside a cell')
    c=Ray(np.array([1],dtype=object),1)
    exp=j if r<=-10 else 0
    for _ in range(exp+1):c=jtimes(c,l,r)
    c=c.times(h0**(-exp))
    if phi:
        check(l>=4 or r<=-4,'absolute shear kink')
        e=jtimes(jtimes(c,l,r),l,r)
        c=(c.pad(e.num.size)-e).times((1 if l>=4 else -1)/(2*E))
    return c

def gram(n,l,r,j,phi=False):
    w=powers(l,r,j,phi)
    g,d=gaunt(n,n)
    check(g.shape[1]>=w.num.size,'insufficient Gram degree')
    k=np.zeros((n,n),dtype=object)
    for q,c in enumerate(w.num):
        if c:k+=g[:,q,:]*c
    return Ray(k,d*w.den).times(r-l)

def value_sum(z,w,degree):
    """Tensor Legendre quadratic with angular numerator weights."""
    k=degree.num.shape[0]
    a=z.num.reshape(-1,len(w),k)
    total=0
    i,j=np.nonzero(degree.num)
    for x in range(len(a)):
        v=a[x]
        for r,t in zip(i,j):
            if r>t:continue
            u=v[:,r]
            d=v[:,t]
            total+=int(np.sum((u*d)*w))*degree.num[r,t]*(1+(r!=t).item())
    check(total>=0,'negative mass')
    return Q(int(total),4*z.den**2*degree.den)

def mean_integral(z,l,r):
    q=jtimes(z,l,r)
    return Q(int(q.num[0]),q.den)*(r-l)

def rd(q):
    return int(q.numerator*POW//q.denominator)

def root3(x,grid=1<<96):
    n=x.numerator*grid**3//x.denominator
    a,b=0,1<<((n.bit_length()+2)//3)
    while b>a+1:
        d=(a+b)//2
        if d**3<=n:a=d
        else:b=d
    check(a**3<=n<b**3,'cube root')
    return Q(a,grid),Q(b,grid)

def show(name,l,u=None,digits=14):
    u=l if u is None else u
    k=10**digits
    a,b=rd_decimal(l,k),-rd_decimal(-u,k)
    def s(n):
        return ('-' if n<0 else '')+str(abs(n)//k)+'.'+str(abs(n)%k).zfill(digits)
    print(name,'[',s(a),',',s(b),']',flush=True)

def rd_decimal(q,k):
    return q.numerator*k//q.denominator

def root_range(l,u):
    check(0<=l<=u,'square root order')
    return max(ZERO,exact(root_up(l)-1)),exact(root_up(u))

def phase_bounds(c):
    l,u=root_range(c*c/2,c*c/2)
    return (l,u) if c>=0 else (-u,-l)

def traces(p,c,s,bits):
    sl,e=next((sl,e) for sl,e in p.elements if e.l==0)
    f=Slab(e,c[sl],s,bits)
    V=endpoint(f.V,-1)
    out={}
    for name,i,m,n in [('phase',2,-1,0),('wave',2,1,0),('streak',0,0,1)]:
        a=Q(int(V.num[i,e.h.coord(m,n)]),V.den)
        out[name]=phase_bounds(a)
        show(name,*out[name],digits=21)
    check(Q(int(V.num[2,e.h.coord(-1,0)]),V.den)==A0*Q(int(c[p.phase]),1<<bits),
          'phase trace normalization')
    return out

def metric(path,response=False,verbose=False,only_X=False):
    p,c,s,bits=read_dyadic(path,lean=True)
    out=traces(p,c,s,bits)
    def record(name,l,r=None):
        out[name]=(l,l if r is None else r)
        show(name,*out[name])
    m0=Q(int(c[0]),1<<bits)
    if response:check(s==0,'nonzero tangent speed')
    record('outer',m0)
    old=None
    old_h=None
    if not response:
        d3=Q(SHEAR)*E/2
        d0,d1=root3(d3)
        aa=Q(s,1<<bits)+m0+d3/E**2
        check(aa>0,'positive formal speed defect')
        record('alpha',A0/d1,A0/d0)
        record('lambda',aa/d1,aa/d0)
        record('s',Q(s,1<<bits))
    t=monotonic()
    names=('mean_transverse','mean_axial','wave_gradient','wave_mass','H1seminorm','L2','mean_integral')
    sums={name:0 for name in names}
    count=0
    for f in slabs(p,c,s,bits,base=not response):
        h=f.h
        # Verify the reconstructed physical velocity at all shared knots
        # independently of continuity of the stored potential traces.
        left=endpoint(f.V,-1)
        if old is None:
            check(not np.any(left.num[:,1:]),'outer physical support')
            check(Q(int(left.num[0,0]),left.den)==m0,'outer physical mean')
        else:
            H=larger(h,old_h)
            jump=np.zeros((3,H.c),dtype=object)
            jump[:,angles_map(H,h)]+=left.num*old.den
            jump[:,angles_map(H,old_h)]-=old.num*left.den
            check(not np.any(jump),'physical velocity jump')
        if f.l==0:check(left.num[0,0]==0,'physical mean pin')
        old=endpoint(f.V,1)
        old_h=h
        if f.axis:check(not np.any(old.num[1:]),'axis transverse value')
        mean=h.m==0
        wave=~mean
        w=((4//((1+(h.m!=0))*(1+(h.n!=0))))).astype(object)
        n=f.G.num.shape[-1]
        check(f.V.num.shape[-1]==n,'velocity degrees')
        quads={}
        def G(j,phi=False):
            if (j,phi) not in quads:quads[j,phi]=gram(n,f.l,f.r,j,phi)
            return quads[j,phi]
        sums['mean_transverse']+=rd(value_sum(f.G[1:,:,mean],w[mean],G(8)))
        sums['mean_axial']+=rd(value_sum(f.G[0:1,:,mean],w[mean],G(2)))
        if np.any(wave):
            sums['wave_gradient']+=rd(value_sum(f.G[:,:,wave],w[wave],G(4)))
            if f.l>=4 or f.r<=-4:
                sums['wave_mass']+=rd(value_sum(f.V[:,wave],w[wave],G(4,True)))
            else:check(-4<=f.l and f.r<=4,'mass boundary kink')
        if not (response or only_X):
            sums['H1seminorm']+=rd(value_sum(f.G,w,G(0)))
            V=f.V
            check(V.den%m0.denominator==0,'mean trace denominator')
            V.num[0,0,0]-=int(m0*V.den)
            sums['L2']+=rd(value_sum(V,w,G(0)))
            sums['mean_integral']+=rd(mean_integral(V[0,0],f.l,f.r))
        count+=1
        if verbose and count%10==0:
            print(count,float(f.l),monotonic()-t,flush=True)
    def bounds(name):
        return Q(sums[name],POW),Q(sums[name]+count,POW)
    l,u=ZERO,ZERO
    for k in names[:4]:
        a,b=bounds(k)
        l+=a
        u+=b
        record(k,*root_range(a,b))
    record('X',*root_range(l,u))
    if not (response or only_X):
        a,b=bounds('L2')
        record('A',*root_range(6*a/E,6*b/E))
        y,z=bounds('H1seminorm')
        record('B',y/(E*d1**2),z/(E*d0**2))
        a,b=bounds('mean_integral')
        record('energy_minus_production',y+4*d3*a,z+4*d3*b)
    print('elapsed',monotonic()-t,flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--response',action='store_true')
    ap.add_argument('--verbose',action='store_true')
    ap.add_argument('--only-X',action='store_true')
    r=ap.parse_args()
    metric(r.path,r.response,r.verbose,r.only_X)
