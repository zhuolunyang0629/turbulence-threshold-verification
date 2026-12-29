"""Exact-integer weighted dual estimate and restricted refinement rows.

The test energy uses J dY and the weight W^(-2r), W=max(1,J/2), with
r=4 for mean rolls, r=1 for mean streaks and r=2 on axial waves.
See proof_notes.md for estimates, limitations and arithmetic assumptions.
"""
from pipe_axis import *
from large_r.localized.mesh import common as angles_map
from math import isqrt

ROUND=1<<160
WEIGHT=1<<96

def ceil_rat(x,scale=ROUND):
    x=Q(x)
    return -((-x.numerator*scale)//x.denominator)

def root_up(x):
    x=Q(x)
    if not x:return 0
    check(x>0,'square root')
    return isqrt(x.numerator*ROUND**2//x.denominator)+1

def exact(x):
    return Q(int(x),ROUND)

def weight(y):
    return max(Q(1),(1-E*y)/2)

@lru_cache(8192)
def angular_info(m,n,pol):
    m=abs(int(m))
    n=int(n)
    p=A0*m
    q=B0*n
    k2=p*p+q*q
    nu=(1+(m!=0))*(1+(n!=0))
    c2=Q(nu)/(k2 if k2 else 1)
    r=2 if m else 4 if pol else 1
    return p,q,k2,c2,r

def alpha_interior(m,n,pol,l,r):
    lo=1-E*r
    hi=1-E*l
    p,q,k2,c2,t=angular_info(m,n,pol)
    fac=weight(l)**(2*t)/lo
    if not k2:return fac
    sigma2=p*p+(max(q-E,0)/hi)**2
    C=max(Q(1),hi*hi+E*E/sigma2)
    if not p and pol:C=Q(1)
    return c2*fac*C

def alpha_trace(m,n,pol,y):
    J=1-E*y
    p,q,k2,c2,t=angular_info(m,n,pol)
    if not k2:
        return abs(y)*max(Q(1),1/J,J/4)
    d=1/p if not q else J/(1+p*J+q)
    hi=J+E*d
    sig=p*p+(max(q-E,0)/hi)**2
    # One-sided average on [Y-d,Y] followed by the FTC.
    C=(2/J)*max(d,1/(d*sig))*max(Q(1),hi/2)**(2*t)
    return c2*C*max(Q(1),J*J)

def table(h,fn,*args):
    v={}
    a=np.empty(h.c,dtype=object)
    for j,(m,n,pol) in enumerate(h.tags):
        key=abs(m),n,pol
        if key not in v:
            v[key]=ceil_rat(fn(*key,*args),WEIGHT)
        a[j]=v[key]
    return a

def normal_trace(h,y,z):
    d=table(h,alpha_trace,y)
    n=z.num
    check(not np.any(n[~h.pol,1]),'nonpoloidal slope')
    # k>=1 for every admitted poloidal mode (p>=2a when n=0).
    check(np.all((abs(h.m[h.pol])>=2)|(h.n[h.pol]>=1)),'poloidal trace constant')
    val=exact_sum((n*n).sum(axis=1)*d)
    return Q(val,WEIGHT*z.den**2)

def normal_interior(h,l,r,b):
    w=table(h,alpha_interior,l,r)
    total=0
    for j in range(0,h.c,512):
        i=slice(j,j+512)
        x=b.num[i,4:]
        total+=exact_sum((x*x).sum(axis=1)*w[i])
    return Q(total,WEIGHT*b.den**2)*(r-l)/4

def axis_mass(h,l,b):
    total=ZERO
    for i,(m,n,pol) in enumerate(h.tags):
        p,q,k2,c2,t=angular_info(m,n,pol)
        if pol:c2*=((1-E*l)**2+E**2/k2)
        total+=c2*Q(int(b.num[i]),b.den)
    return total

def joint_rows(h,old_h,old,new_h,new,y,phase):
    """Sum before rounding, including modes that cease on either side."""
    z=np.zeros((h.c,2),dtype=object)
    den=lcm(old.den,new.den,phase.denominator)
    z[angles_map(h,old_h)]+=old.num*(den//old.den)
    z[angles_map(h,new_h)]+=new.num*(den//new.den)
    if y==0:
        z[0,0]=0
        z[h.resize[-1,0,False],0]+=int(den*phase)
    return Ray(z,den)

def larger(h,k):
    if h.M>=k.M and h.N>=k.N:return h
    if k.M>=h.M and k.N>=h.N:return k
    return Angles(max(h.M,k.M),max(h.N,k.N),A,B)

class Balance:
    def __init__(self,p,c,bits,v=None,vbits=None):
        self.p=p
        self.f=np.zeros(p.size)
        self.prev_h=Angles(0,0,A,B)
        self.prev=Ray(np.zeros((1,2),dtype=object),1)
        beta=Q(1000)
        if v is None:
            check(c[p.phase]==0,'axial phase')
            self.phase=Q(0)
        else:
            self.phase=beta*A0**2*Q(int(v[p.phase]),2<<vbits)
        self.joints=0
        self.bulk=0
        self.loss=0
        self.axis=0
        self.records=[]

    def add(self,sl,e,u,b,prove=True):
        h=larger(self.prev_h,b.h)
        l,r=u.l,u.r
        left=b.raw[:,:2]
        joint=joint_rows(h,self.prev_h,self.prev,b.h,left,l,self.phase)
        # Restricted vector of exact-integer low-order residuals for refinement.
        ix=angles_map(b.h,e.h)
        z1=b.raw.num[ix,:e.L+4].copy()
        z1[:,:2]=0
        z1=Ray(z1,b.raw.den).decimal()
        z1[:,:2]=Ray(joint.num[angles_map(h,e.h)],joint.den).decimal()
        t=e.restrict(z1*numerical_scale(e.h,u.rad,e.L))
        if not u.axis:
            self.f[sl.start:sl.start+e.free]=t[:e.free]
        else:self.f[sl]=t
        if prove:
            if u.axis:
                joint=joint_rows(h,self.prev_h,self.prev,b.h,b.left,l,self.phase)
                m=axis_mass(b.h,l,b.mass)
                loss=root_up(b.penalty)
                self.axis+=loss
            else:
                m=normal_interior(b.h,l,r,b.raw)
                loss=root_up((32*b.error)**2*(r-l)*(1-E*l)**5*weight(l)**8)
                self.loss+=loss
            j=normal_trace(h,l,joint)
            self.joints+=root_up(j)
            self.bulk+=ceil_rat(m)
            self.records.append((float(l),float(j)**.5,float(m)**.5,float(exact(loss))))
        self.prev_h=b.h
        self.prev=Ray(b.raw.num[:,2:4].copy(),b.raw.den)

    def summary(self):
        v=[exact(self.joints),exact(root_up(exact(self.bulk))),exact(self.loss),exact(self.axis)]
        return (*v,sum(v))

def evaluate(p,c,s,bits,v=None,vbits=None,workers=1,verify=True,verbose=True,
             native=None,limit=None):
    """One independent check at an exact trial; optional polarized speed tangent."""
    start=monotonic()
    own=native is None
    if own:native=Native(workers)
    out=Balance(p,c,bits,v,vbits)
    old=[None,None]
    try:
        for j,(sl,e) in enumerate(p.elements):
            f=Slab(e,c[sl],s,bits,minimal=True)
            g=None if v is None else Slab(e,v[sl],-(1<<vbits),vbits,base=False,minimal=True)
            if verify:
                idx=angles_map(p.angles,e.h)
                for it,a in enumerate((f,g)):
                    if a is None:continue
                    tr=np.zeros((2,p.angles.c,2),dtype=object)
                    tr[:,idx]=a.trace
                    if old[it] is None:
                        check(not np.any(tr[0,1:]),'outer support')
                        data=c if it==0 else v
                        check(tr[0,0,0]==data[0],'outer mean trace')
                    else:check(np.array_equal(old[it],tr[0]),'interface traces')
                    old[it]=tr[1]
                    if not a.l:check(tr[0,0,0]==0,'mean pin')
            if f.axis:b=Axis(f,g)
            else:
                cut=None if verify else (e.h.M,e.h.N,e.L)
                b=Bulk(native,f,g,cut=cut)
            out.add(sl,e,f,b,prove=verify)
            if verbose and not verify and j%5==0:
                print('restricted',j,'Y',e.l,'time',monotonic()-start,
                      'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,flush=True)
            if verbose and verify:
                print('%3d %10.5g  %.4e %.4e %.2e   %.2fs   %.1fMiB'%(
                    j,*out.records[-1],monotonic()-start,
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20),flush=True)
            del f,g,b
            if limit and j+1>=limit:break
        if verify and not limit:
            for t in old:
                if t is not None:check(not np.any(t[1:]),'axis clamping')
    finally:
        if own:native.close()
    if verify and not limit:
        print('joints, interior, flux error, axis penalty, total',
              *['%.12g'%float(x) for x in out.summary()],flush=True)
        print('exact total at scale 2^-160 =',int(out.summary()[-1]*ROUND),flush=True)
    print('retained rows norm %.8g'%la.norm(out.f),'time %.1fs'%(monotonic()-start),flush=True)
    return out

def file_data(path,tangent=None):
    p,c,s,bits=read_dyadic(path,lean=True)
    if tangent is None:return p,c,s,bits,None,None
    q,w,t,n=read_dyadic(tangent,lean=True)
    check(np.array_equal(q.points,p.points) and
          np.array_equal(q.original.cuts,p.original.cuts) and
          np.array_equal(q.right_mesh.cuts,p.right_mesh.cuts) and t==0,'tangent mesh')
    return p,c,s,bits,w,n

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('path')
    arg.add_argument('--tangent')
    arg.add_argument('--workers',type=int,default=1)
    arg.add_argument('--out')
    arg.add_argument('--require',type=Q,help='require the full dual norm strictly below this rational')
    arg.add_argument('--limit',type=int)
    arg.add_argument('--low',action='store_true')
    k=arg.parse_args()
    d=file_data(k.path,k.tangent)
    b=evaluate(*d,workers=k.workers,verify=not k.low,limit=k.limit)
    if k.require is not None:
        check(not k.low and not k.limit,'a partial computation cannot verify a bound')
        check(b.summary()[-1]<k.require,'dual norm target missed')
        print('verified dual norm <',k.require,flush=True)
    if k.out:np.savez(k.out,f=b.f,records=np.array(b.records))

if __name__=='__main__':main()
