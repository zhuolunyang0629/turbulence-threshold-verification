"""Find a finite-mode pipe travelling wave near an annular Couette profile.

The outer and inner boundaries of the search domain are artificial. Numerical
roots need full residual and inverse estimates before any existence inference.
"""
from curved import *
from sample import sample
import argparse

def speed_force(p,x):
    """Weak derivative with respect to the additive velocity s."""
    f=np.zeros(p.size)
    for sl,e in p.elements:
        V,_=kinematics(e,x[sl],p.eps)
        V[0,0]=0
        T=np.zeros((3,*V.shape))
        T[0]-=V
        T[:,0]-=V
        f[sl]+=pair(e,T,e.eps)
    return f

def augmented(p,x,S,tol=1.e-9,limit=20,refresh=2,verbose=True):
    t=monotonic()
    old=np.inf
    x=x.copy()
    b=p.phase
    R=None
    for j in range(limit+1):
        f=p.residual(x,S)
        err=np.hypot(la.norm(f),p.beta*x[b])
        if verbose:
            print('step',j,'err %.5g'%err,'normalized %.10g'%p.obstruction(x),
                  's %.10g'%p.speed,'time %.2f'%(monotonic()-t),flush=True)
        if err<tol:
            return x
        if j==limit or err>1.e8 or not np.isfinite(err):break
        if R is None or not j%refresh or err>old:
            R=None
            R=Factor(p,x,S)
            w=-R.solve(speed_force(p,x))
            if verbose:
                print('d(normalized)/ds',p.obstruction(w),flush=True)
        old=err
        z=-R.solve(f)
        ds=-(x[b]+z[b])/w[b]
        if not np.isfinite(ds) or abs(ds)>100.:break
        x+=z+ds*w
        p.update(p.eps,p.speed+ds)
    raise ArithmeticError('no augmented root: %.8g'%err)

def report(p,x,S):
    d=(.5*S*p.eps)**(1./3.)
    C=d/p.eps
    alpha=p.a/d
    lam=C*C+(x[0]+p.speed)/d
    M=p.b/p.eps
    J=0.
    E=0.
    wave=0.
    for sl,e in p.elements:
        V,G=kinematics(e,x[sl],p.eps)
        V[0,0]-=x[0]
        J+=(V**2).sum((0,1))@(e.g.w*e.J)
        E+=(G**2).sum((0,1,2))@(e.g.w*e.J)
        wave+=(V[:,e.h.m!=0]**2).sum((0,1))@(e.g.w*e.J)
    J0=J+(x[-1]-x[0])**2*(1.-p.eps*p.inner)**2/(2*p.eps)
    # Integral after constant continuation inside the artificial inner radius.
    A=np.sqrt(6*J0/p.eps)
    B=E/(p.eps*d*d)
    print('data',dict(a=float(p.a),b=float(p.b),S=float(S),eps=float(p.eps),
          m=float(M),s=float(p.speed),d=float(d),C=float(C),alpha=float(alpha),
          lam=float(lam),A=float(A),B=float(B),wave=float(wave),
          outer=float(x[0]),inner=float(x[-1]),phase=float(x[p.phase]),
          residual=la.norm(p.residual(x,S))),flush=True)

def seed(a=.825,b=1.5,S=210,m=11,H=22,I=7,spec=(3,4,5),verbose=False):
    d,x,_=sample(*spec,H,a,b,S,verbose=False)
    p=Annulus(d,inner=I)
    y=p.extend(x)
    eps=b/m
    h=y.copy()
    for j,e in enumerate(np.linspace(0.,eps,6)[1:]):
        p.update(e)
        v=p.solve(2*y-h,S,tol=1.e-8,refresh=8,verbose=verbose)
        h,y=y,v
        print('curvature',e,p.obstruction(y),y[0],y[-1],flush=True)
    return p,y

def change(p,x,S,M,N,L,H,I,a=None,b=None,m=None,speed=None,quad=None):
    a=p.a if a is None else a
    b=p.b if b is None else b
    eps=p.eps if m is None else b/m
    d=model(M,N,L,H,a=a,b=b)
    q=Annulus(d,eps,inner=I,quad=quad)
    q.update(eps,p.speed if speed is None else speed)
    return q,q.transfer(p,x)

def params(p):
    return (p.M,p.N,p.L,p.H,p.inner)

def sweep(p,x,S,alist,folder=None):
    x0=None
    a0=None
    for a in alist:
        q,z=change(p,x,S,*params(p),a=a)
        if x0 is not None:z+=(a-p.a)/(p.a-a0)*(x-x0)
        v=q.solve(z,S,refresh=7,tol=1.e-8)
        R=Factor(q,v,S)
        w=-R.solve(speed_force(q,v))
        R=None
        print('sweep',a,q.obstruction(v),q.obstruction(w),v[0],v[-1],flush=True)
        if folder:
            q.save(Path(folder)/('m%d_a%.7g.npz'%(int(round(q.b/q.eps)),a)),v,S)
        x0,a0=x,p.a
        x,p=v,q

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--a',type=float)
    parser.add_argument('--b',type=float)
    parser.add_argument('--S',type=float)
    parser.add_argument('--m',type=int)
    parser.add_argument('--spec',type=int,nargs=5)
    parser.add_argument('--speed',type=float)
    parser.add_argument('--quad',type=int)
    parser.add_argument('--from',type=str,dest='initial')
    parser.add_argument('--save',type=str)
    parser.add_argument('--augmented',action='store_true')
    parser.add_argument('--pre',action='store_true')
    parser.add_argument('--sweep',type=float,nargs=3)
    parser.add_argument('--folder',type=str)
    parser.add_argument('--refresh',type=int,default=3)
    parser.add_argument('--verbose',action='store_true')
    args=parser.parse_args()
    if args.initial:
        q,v,S=read_annulus(args.initial)
        S=S if args.S is None else args.S
        p,x=change(q,v,S,*(args.spec or params(q)),a=args.a,b=args.b,m=args.m,
                   speed=args.speed,quad=args.quad)
    else:
        M,N,L,H,I=args.spec or [3,4,5,22,7]
        S=args.S or 210.
        p,x=seed(args.a or .825,args.b or 1.5,S,args.m or 11,H,I,(M,N,L),args.verbose)
    if args.pre:
        x=p.solve(x,S,verbose=True,refresh=6)
    if args.augmented:
        x=augmented(p,x,S,refresh=args.refresh)
    report(p,x,S)
    if args.save:p.save(args.save,x,S)
    if args.sweep:
        start,stop,step=args.sweep
        sweep(p,x,S,np.arange(start,stop+step*.1,step),folder=args.folder)

if __name__=='__main__':
    main()
