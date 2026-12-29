"""Rational combination of the reported adjoint bounds for the pipe.

Reads records of completed calculations. This is the scalar part only.
Use verify_pipe.py for the coefficient, profile, and adjoint calculations.
"""
import argparse, hashlib, json, sys
from pathlib import Path
from math import isqrt
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parents[1]
EXPECTED={
 "pipe-compute/profiles/dyadic16.npz":'752f2a6cad442b98869f12993e257dd4394d399f427cf783b75e8d5b866a39ce',
 "pipe-analysis/measurements.npz":'0e3a2db8cb42064ba6850723325a8f12cc97299fe6c53937621ad3cf1807489f',
 "pipe-analysis/compact.dat":'80e7fd22be8d6dbfe4323e4b233c0b955828759ad24d6f548ca47811e938ca56',
 "pipe-compute/profiles/int34.npz":'192e3c7c9523485f4212ff5e8fe92b93b436b14daf5facc0d964699d9c4e4ca5',
 "pipe-compute/profiles/tangent16.npz":'9ca4db8fa8cc0b8150f06905fe8b0748308f5ab31b4172ed67d65e0f02c0f9b3',
}
N=3365
JOBS=['speed','main','wave','mean','traces']
DEFAULT=Path(__file__).resolve().parent/'checks'

def require(ok,msg):
    if not ok:raise ValueError(msg)

def check_files():
    for name,digest in EXPECTED.items():
        h=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        require(digest==h,"wrong input "+name)

def above_root(z,bits=48):
    require(z>=0,'norm square')
    y=z*(1<<(2*bits))
    x=isqrt(y.numerator//y.denominator)
    return Q(x+(x*x<y),1<<bits)

def up(z,places=9):
    n=10**places
    q=-((-z*n)//1)
    require(q>=0,'decimal')
    return f'{q//n}.{q%n:0{places}d}'

def records(path):
    for line in path.read_text().splitlines():
        if ' CERT ' not in line:continue
        obj=json.loads(line.split(' CERT ')[1])
        require(obj["profile"]==list(EXPECTED.values())[:2],"unrecognized input pair")
        ids=obj['ids']
        require(1<=len(ids)<=16 and all(type(i) is int and -1<=i<N for i in ids),'row id')
        if -1 in ids:require(ids==[-1],'mixed speed')
        C,b=Q(obj["norm"]),Q(obj["bound"])
        parts=list(map(Q,obj['parts']))
        require(len(parts)==6 and C>=0 and min(parts)>=0 and b>=sum(parts),'unsound batch total')
        yield ids,C,b

def constants(C,eta,g,d,printout=True):
    """Use analytic bounds proved in exterior, compact, and closure.
    Other scalar inputs are the comparisons required by pipe-compute/verify.py.
    """
    C0,E0,K=30000,Q('.10'),300000
    g0,d0=Q('.023824'),Q('2.5e-8')
    require(C<C0 and eta<E0,'combined adjoint bounds')
    require(g<g0 and d<d0,'phase adjoint bounds')
    test=Q(3804,K)+Q(3,K*K)+(E0+Q(C0,K))**2
    require(test<Q(1,16),"fixed speed energy comparison")
    # Exact response with an error in the reference fixed-speed equation.
    wh=Q('6.686')
    ds=Q('3.67e-8')
    pivot=Q('1.02356e-5')-(g0+K*d0)*ds
    require(pivot>Q('1.0234e-5'),"phase pivot")
    ks=(g0+K*d0)/pivot
    kh=K+(wh+K*ds)*ks
    require(ks<3100 and kh<322000,'free speed comparison')
    m0=64
    Lam=330000
    require(kh<Lam and m0*ks<Lam,'product-space bound')
    dv=Q('5.69e-8')
    df=Q('1.12e-8')
    delta=Q('2.01e-18')
    E=dv+df/m0
    Q0=17+Q('1.28')/m0
    r=Q('1e-12')
    ball=Lam*(delta+E*r+Q0*r*r)
    lip=Lam*(E+2*Q0*r)
    require(ball<Q('6.83e-13')<r and lip<Q('.019')<1,'strict contraction')
    # Limit perturbation on the extension with the constant inlet subtracted.
    eps=Q(3,22)
    j0=Q(26,11)
    ell_lo=Q('2.42')
    require(ell_lo**3<105*eps,'length lower bound')
    require(6/eps*(j0/eps)**2<116**2,'velocity error')
    require((Q('3.16')+Q(1,m0))/ell_lo<Q('1.32'),'phase speed error')
    require(Q('62882.24341076')<63000 and
            2*above_root(63000/(eps*ell_lo**2))+r/(eps*ell_lo**2)<562,
            'pressure error')
    require(Q('2704.2303954185')-116*r>Q('2704.230395418') and
            Q('2704.2303954187')+116*r<Q('2704.230395419'),'velocity bracket')
    require(Q('368.7160795617')-Q('1.32')*r>Q('368.716079561') and
            Q('368.7160795618')+Q('1.32')*r<Q('368.716079562'),'speed bracket')
    require(Q('62882.24341074')-562*r>Q('62882.2434107') and
            Q('62882.24341076')+562*r<Q('62882.2434108'),'pressure bracket')
    if printout:
        print("Energy bound at K=300000 <=",up(test),"< 1/16")
        print("Speed pivot magnitude >",Q('1.0234e-5'))
        print("Speed and field inverse bounds",up(ks),up(kh))
        print("Closed ball lhs <=",up(ball,18),"<",r,"Lipschitz <=",up(lip))
        print("All scalar implications passed.")

def aggregate(directory,partial=False,extra=()):
    check_files()
    speed=None
    total=set()
    C2=D2=Q(0)
    print('Contributions rounded upwards')
    for path in [directory/(j+'.log') for j in JOBS]+list(extra):
        if partial and not path.exists():continue
        c2=d2=Q(0)
        keep=set()
        nb=0
        for ids,c,d in records(path):
            if ids==[-1]:
                require(speed is None,"duplicate phase test")
                speed=(c,d)
                print("Speed row",up(c),up(d,12))
                continue
            for i in ids:
                require(i not in total,f"observation {i} already checked")
                total.add(i)
                keep.add(i)
            nb+=1
            c2+=c*c
            d2+=d*d
        if keep:
            print(path.name,nb,"batches",len(keep),"rows",up(above_root(c2)),up(above_root(d2),12))
        C2+=c2
        D2+=d2
    C=above_root(C2)
    eta=above_root(D2)
    print(len(total),"of",N,"rows. C <=",up(C),"eta <=",up(eta,12))
    if partial:
        print("Progress report. No conclusion on the inverse.")
        return
    require(total==set(range(N)) and speed is not None,'incomplete row coverage')
    constants(C,eta,*speed)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,default=DEFAULT)
    p.add_argument('--progress',action='store_true')
    p.add_argument('--extra',type=Path,nargs='*',default=[])
    a=p.parse_args()
    aggregate(a.directory,partial=a.progress,extra=a.extra)

