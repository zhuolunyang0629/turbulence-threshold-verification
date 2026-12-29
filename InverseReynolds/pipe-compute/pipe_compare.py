"""Certified operator perturbation by a pair of exact polynomial fields.

The norm is the primal X to dual test E* norm in the fixed-speed bordered
form. The two fields must have the same radial knots where they overlap.
Beyond either outer cutoff continue that profile by its axial mean.
"""
from pipe_metrics import *

def cells(p,c,s,bits):
    return {(e.l,e.r):(sl,e) for sl,e in p.elements}

def zone_fields(f,g,c0):
    """Exact coefficient 1-sums for differences of the transporting velocity."""
    if g is None:
        h=f.h
        den=lcm(f.V.den,f.speed.denominator,c0.denominator)
        v=f.V.num*(den//f.V.den)
        v[0,0,0]+=int((f.speed-c0)*den)
    else:
        h=larger(f.h,g.h)
        k=max(f.V.num.shape[-1],g.V.num.shape[-1])
        den=lcm(f.V.den,g.V.den,f.speed.denominator,g.speed.denominator)
        v=np.zeros((3,h.c,k),dtype=object)
        for fld,sign in ((f,1),(g,-1)):
            ids=angles_map(h,fld.h)
            v[:,ids,:fld.V.num.shape[-1]]+=fld.V.num*(sign*(den//fld.V.den))
        v[0,0,0]+=int((f.speed-g.speed)*den)
    m=h.m==0
    return tuple(Q(int(np.sum(abs(a))),den) for a in (v[1:,m],v[0,m],v[:,~m]))

def compare_files(path,path0,verbose=False):
    t=monotonic()
    P=read_dyadic(path,lean=True)
    Q0=read_dyadic(path0,lean=True)
    if Q0[0].H>P[0].H:P,Q0=Q0,P
    p,c,s,bits=P
    q,b,u,nb=Q0
    check(np.array_equal(p.points[p.points>=q.points[0]],q.points),'mismatched overlapping knots')
    L=cells(*Q0)
    c0=Q(int(b[0])+u,1<<nb)
    c1=Q(int(c[0])+s,1<<bits)
    h=1-E*rational_y(p.points[0])
    d2=0
    qs=ZERO
    ps=abs(c1-c0)*min(H0,H0**3/h**2)/(B0-E) if h>=H0 else abs(c1-c0)*H0/(B0-E)
    ws=abs(c1-c0)/A0
    deriv2=0
    for j,(sl,e) in enumerate(p.elements):
        f=Slab(e,c[sl],s,bits)
        if (e.l,e.r) in L:
            key,g=L[e.l,e.r]
            g=Slab(g,b[key],u,nb)
        else:
            check(e.r<=q.points[0],'interval mismatch')
            g=None
        l,r=f.l,f.r
        a,bx,fx=zone_fields(f,g,c0)
        hi=1-E*l
        lo=1-E*r
        w=max(Q(1),hi/H0)
        w0=max(Q(1),lo/H0)
        d2+=ceil_rat((r-l)*max(abs(l),abs(r))*max(1,hi)*(w*a+w*w*fx)**2)
        qs=max(qs,hi*(a+w*fx)/(B0-E))
        ps=max(ps,hi*(a+bx/w0**3+fx/w0**2)/(B0-E))
        ws=max(ws,(a+bx+w*w*fx)/A0)
        deriv2+=ceil_rat((r-l)*hi*w**4*fx**2)
        if verbose:
            print('%4d %10g %.3e %.3e %.3e  %.1fs'%(j,float(l),float(a),float(bx),float(fx),
                                                        monotonic()-t),flush=True)
        del f,g
    d=exact(root_up(exact(d2)))
    eta=2*exact(root_up(exact(d2)+qs**2+ps**2+ws**2))
    speed=exact(root_up(exact(deriv2)))
    for name,x in zip(('d','q','p','wave','operator','speed column'),(2*d,2*qs,2*ps,2*ws,eta,speed)):
        show(name,x,digits=21)
    return eta,speed

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('p')
    a.add_argument('q')
    a.add_argument('--verbose',action='store_true')
    k=a.parse_args()
    compare_files(k.p,k.q,verbose=k.verbose)
