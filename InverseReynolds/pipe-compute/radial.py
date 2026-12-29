"""Axis and radial tail extension for the m=11 annular pipe calculation."""
from candidate import *
from time import monotonic
import resource

A=403./512
B=1.5
EPS=3./22
SHEAR=210.
AXIS=22./3

def layout(points,cuts,lean=False):
    if not lean:
        return Mesh(points,*cuts.T,A,B)
    from types import SimpleNamespace
    from large_r.localized.angles import Angles
    ns=SimpleNamespace(points=points,cuts=cuts,a=A,b=B,H=points[-1],elements=[],lean=True)
    ns.M,ns.N,ns.L=cuts.max(0)
    cache={}
    for m,n,l in cuts:
        if (m,n) not in cache:cache[m,n]=Angles(m,n,A,B)
        ns.elements.append((None,SimpleNamespace(h=cache[m,n],L=l)))
    ns.angles=ns.elements[0][1].h
    return ns

def extended(M=5,N=7,L=7,H=256,extra=0,quad=None,beta=1.e3,lean=False):
    """Construct a solenoidal finite-element mesh; clipping is user-controlled."""
    pts=[0.,.25,.5,.75,1.,1.25,1.5,2.,2.5,3.,3.5,4.,5.,6.,7.,8.,
         10.,12.,14.,16.,18.,20.,22.,24.,26.,28.,30.,32.,34.,36.,38.,40.,42.,44.,46.,48.,
         50.,52.,54.,56.,58.,60.,62.,64.]
    k=64
    while k<H:
        pts.extend([k*1.125,k*1.25,k*1.375,k*1.5,k*1.625,k*1.75,k*1.875,k*2.])
        k*=2
    left=np.array([v for v in pts if v<=H])
    if left[-1]!=H:raise ValueError(H)
    right=np.array([0.,.25,.5,.75,1.,1.25,1.5,2.,2.5,3.,3.5,4.,5.,5.5,6.,
                    6.5,6.875,7.,7.125,7.1875,7.25,7.28125,7.3125,AXIS])
    def lcut(t):
        if t<1.5:k=(M,N)
        elif t<3:k=(18,24)
        elif t<5:k=(12,18)
        elif t<7:k=(8,12)
        elif t<10:k=(6,10)
        elif t<14:k=(5,8)
        elif t<18:k=(4,7)
        elif t<24:k=(3,6)
        elif t<30:k=(2,5)
        elif t<44:k=(2,4)
        elif t<56:k=(1,4)
        elif t<64:k=(1,3)
        elif t<128:k=(0,3)
        elif t<256:k=(0,2)
        else:k=(0,1)
        if not extra:
            if t>=1.5:k=min(k[0],4),min(k[1],6)
            if t>=3:k=min(k[0],3),min(k[1],5)
            if t>=6:k=min(k[0],2),min(k[1],4)
            if t>=12:k=min(k[0],2),min(k[1],3)
        return min(M,k[0]),min(N,k[1]),L
    def rcut(t):
        if t<1.5:k=(M,N)
        elif t<2:k=(20,25)
        elif t<3:k=(15,18)
        elif t<4:k=(10,12)
        elif t<5:k=(8,8)
        elif t<6:k=(7,6)
        elif t<6.5:k=(6,4)
        elif t<7:k=(6,3)
        elif t<7.1875:k=(6,2)
        elif t<7.3125:k=(6,1)
        else:k=(6,0)
        if not extra:
            if t>=1.5:k=min(k[0],4),min(k[1],5)
            if t>=3:k=min(k[0],4),min(k[1],4)
            if t>=5:k=min(k[0],4),min(k[1],3)
        return min(M,k[0]),min(N,k[1]),L
    def final(t,side):
        if side<0:
            chart=[(.75,34,46,24),(1.,31,45,24),(1.25,29,43,24),(1.5,24,38,24),
                   (2.,22,33,30),(2.5,18,29,28),(3.,16,23,26),(4.,14,21,24),
                   (5.,12,18,25),(7.,10,14,24),(10.,8,12,25),(14.,6,10,24),
                   (18.,5,8,22),(24.,4,7,21),(32.,3,6,20),(44.,2,5,20),
                   (64.,1,4,19),(128.,0,4,19),(256.,0,3,18),(512.,0,2,16),
                   (1.e9,0,1,15)]
        else:
            chart=[(.5,34,46,24),(.75,31,43,24),(1.,27,40,24),(1.25,23,34,24),
                   (1.5,21,29,24),(2.,18,26,29),(2.5,16,21,26),(3.,14,18,24),
                   (4.,11,14,24),(5.,9,10,24),(6.,8,7,24),(6.5,7,5,24),
                   (7.,6,4,29),(7.1875,6,3,28),(7.25,6,2,30),
                   (7.3125,6,1,33),(1.e9,6,0,10)]
        for lim,m,n,l in chart:
            if t<lim:return min(M,m),min(N,n),min(L,l)
    lc=np.array([(final(t,-1) if extra==2 else lcut(t)) for t in left[:-1]])
    rc=np.array([(final(t,1) if extra==2 else rcut(t)) for t in right[:-1]])
    d=layout(left,lc,lean=lean)
    r=layout(right,rc,lean=lean)
    return Annulus(d,EPS,beta=beta,quad=quad,right_mesh=r)

def projected_root(p,x,S,tol=1.e-9,limit=10,refresh=7,verbose=True):
    """Scalar Newton on the phase condition, recorrecting in the bordered chart."""
    t=monotonic()
    err=np.inf
    for j in range(limit):
        x=p.solve(x,S,tol=tol*.5,refresh=refresh,verbose=verbose)
        obs=p.obstruction(x)
        if verbose: print('chart',j,p.speed,obs,monotonic()-t,flush=True)
        if abs(2*p.eps*obs)<tol:return x
        R=Factor(p,x,S)
        w=-R.solve(speed_force(p,x))
        R=None
        slope=p.obstruction(w)
        ds=-obs/slope
        if not np.isfinite(ds) or abs(ds)>50.:break
        p.update(p.eps,p.speed+ds)
        x+=ds*w
    raise ArithmeticError('projected root failure')

def show(p,x,S):
    report(p,x,S)
    print('size',p.size,'memory',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,flush=True)
    for sl,e in p.elements:
        if -10<e.r and e.l<5:continue
        V,G=kinematics(e,x[sl],p.eps)
        m=e.h
        C=np.sqrt((V**2).sum(0))
        err=np.max(abs(e.residual(x[sl],S)))
        print('%.7g %.7g'%(e.l,e.r),*['%.3e'%r for r in [
            C[1:].max(initial=0.),C[m.m!=0].max(initial=0.),
            C[m.n!=0].max(initial=0.),C[(m.m!=0)&(m.n!=0)].max(initial=0.),
            np.max(abs(G[0,1,0])),err]],flush=True)

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('source')
    arg.add_argument('--save')
    arg.add_argument('--spec',type=int,nargs=4,default=(5,7,7,256))
    arg.add_argument('--extra',type=int,default=0)
    arg.add_argument('--quad',type=int)
    arg.add_argument('--tol',type=float,default=1.e-9)
    arg.add_argument('--chart',action='store_true')
    arg.add_argument('--pre',action='store_true')
    arg.add_argument('--nosolve',action='store_true')
    k=arg.parse_args()
    q,u,S=read_annulus(k.source)
    p=extended(*k.spec,extra=k.extra,quad=k.quad)
    p.update(p.eps,q.speed)
    x=p.transfer(q,u)
    print('dimensions',p.size,len(p.elements),'speed',p.speed,flush=True)
    if not k.nosolve:
        if k.pre:x=p.solve(x,S,tol=k.tol,refresh=8,verbose=True)
        x=(projected_root if k.chart else augmented)(p,x,S,tol=k.tol)
    if k.save:p.save(k.save,x,S)
    show(p,x,S)

if __name__=='__main__':main()
