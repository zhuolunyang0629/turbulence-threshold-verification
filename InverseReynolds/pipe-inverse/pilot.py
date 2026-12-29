"""Condition estimates and direct Galerkin solves. These only propose tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pipe-compute"))
from candidate import *
from annulus import pair
from large_r.localized.angles import Angles
from large_r.localized.rational import basis
from large_r.localized.observe import labels

PATH=Path("/private/tmp/pipe-center-search/c11")

def data(path='working5'):
    return read_annulus(PATH/(path+'.npz'))


class Border:
    def __init__(self,p,x,S):
        self.p=p
        self.slot=p.phase
        self.col=speed_force(p,x)
        self.fac=Factor(p,x,S)
        self.w=self.fac.solve(self.col)
        self.e=np.zeros(p.size)
        self.e[self.slot]=1.
        self.ad=self.fac.adjoint(self.e)
        self.pivot=self.w[self.slot]

    def solve(self,f):
        v=self.fac.solve(f)
        s=v[self.slot]/self.pivot
        return (v-np.multiply.outer(self.w,s)),s

    def adjoint(self,b,t):
        x=self.fac.adjoint(b)
        return x-np.multiply.outer(self.ad,(self.w@b-t)/self.pivot)


def metric(p,h,power=0,wave=0.):
    """Gradient metric applied in the finite approximation."""
    g=np.zeros_like(h)
    for sl,e in p.elements:
        V,G=kinematics(e,h[sl],p.eps)
        W=np.maximum(1,e.J/(1+10*p.eps))
        T=G*(W**(4*power))
        # At axial index zero the horizontal mean and streak take power 1,
        # the two transverse rolls take power 4.
        zz=e.h.nz
        T[0,:,:zz]=G[0,:,:zz]*(W**(2*power))
        T[1:,:,:zz]=G[1:,:,:zz]*(W**(8*power))
        theta=e.phase
        e.phase=None
        g[sl]+=pair(e,T,e.eps)
        e.phase=theta
    return g


def power_estimate(p,x,S,steps=9):
    t=monotonic()
    rng=np.random.default_rng(20261222)
    y=rng.standard_normal(p.size)
    b=Border(p,x,S)
    print("ndof",p.size,"cost",monotonic()-t,"pivot",b.pivot,
          "dual",b.ad@b.col,"speed bound",np.sqrt(b.ad@metric(p,b.ad,-1))/abs(b.pivot),
          "ds gradient",np.sqrt(b.w@metric(p,b.w,1)),flush=True)
    for j in range(steps):
        f=metric(p,y,-1)
        v,s=b.solve(f/np.sqrt(y@f))
        z=metric(p,v,1)
        print(j,"gradient",np.sqrt(v@z+s*s),"s",s,flush=True)
        y=b.adjoint(z,s)


if __name__=="__main__":
    power_estimate(*data(*sys.argv[1:]))
