"""Rigorous Legendre-Fourier products using 120-bit fixed fractions.

The native module is the project's fixed.c with only the binary point
changed. The Python helpers are imported independently of the 100-bit
module, so that the fixed scale of both modules is explicit and stable.
"""
from pipe_profile import *
import ctypes as ct
import tempfile
import importlib.util
import subprocess
from concurrent.futures import ThreadPoolExecutor

spec=importlib.util.spec_from_file_location('src.rig._pipe_fixed',
                                          BASE/'src/rig/fixed.py')
fixed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)
fixed.BITS=120
fixed.UNIT=1<<120

class Native(fixed.Fixed):
    def __init__(self,workers=2):
        check(1<=workers<=32 and sys.byteorder=='little','fixed configuration')
        self.workers=workers
        tmp=Path('/private/tmp/pipe-center-search') if sys.platform=='darwin' else Path('/tmp/pipe-center-search')
        tmp.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='flux-',dir=tmp) as path:
            target=Path(path)/'fixed.so'
            kind='-dynamiclib' if sys.platform=='darwin' else '-shared'
            subprocess.run(['cc','-std=c11','-O3','-fPIC',kind,
                            str(Path(__file__).with_name('pipe_fixed.c')),'-o',str(target)],
                            check=True)
            self.lib=ct.CDLL(str(target))
        I,P=ct.c_int,ct.c_void_p
        self.lib.fixed_mm.argtypes=[I]*3+[P]*3+[I,I]
        self.lib.fixed_flux.argtypes=[I]*5+[P,P,I,P,I,P,I,I]
        self.pool=ThreadPoolExecutor(workers)

def round_up_two(a,b):
    """Return a rational power of two >= a/b for a>=0,b>0."""
    if not a:return Q(1)
    k=int(a).bit_length()-int(b).bit_length()
    q=Q(2)**k
    if q*b<a:q*=2
    return q

class Words:
    odd=False
    kappa=0
    def __init__(self,f):
        self.h=h=f.h
        self.W=f.W
        self.shape=(max(int(h.M),1),max(int(h.N),1),f.W.num.shape[-1]-4)
        self.scale=None

    def words(self):
        h=self.h
        W=self.W
        M,N,L=self.shape
        m=np.repeat(signed_index(np.arange(h.nx)),h.nz)
        n=np.tile(signed_index(np.arange(h.nz)),h.nx)
        nu=(1+(m!=0))*(1+(n!=0))
        phase=(m<0).astype(int)+(n<0)
        a=np.zeros((3,M+1,N+1,2,L+4),dtype=object)
        factor=((4//nu)*np.where(phase==0,1,-1)).astype(object)
        for i in range(3):
            zphase=(m+(i==2))%2
            valid=(n<0)==(zphase==1)
            check(not np.any(W.num[i,~valid]),'shift reflection')
            ids=(i,abs(m[valid]),abs(n[valid]),phase[valid]%2)
            a[ids]=W.num[i,valid]*factor[valid,None]
        den=4*W.den
        mag=4*max(int(np.sum(abs(v))) for v in a)
        scale=round_up_two(mag,den)
        check(scale*den>=mag,'word scale')
        self.scale=scale if mag else Q(0)
        u=(a<<(fixed.BITS+scale.denominator.bit_length()-1))//(den*scale.numerator)
        check(np.max(abs(u))<=fixed.UNIT,'word range')
        return fixed.pack(u),1

class Flux:
    """Upper triangular <W_i W_j P_k>, or its polarization."""
    idx=((0,1,2),(1,3,4),(2,4,5))
    def __init__(self,native,f,g=None):
        u=Words(f)
        v=None if g is None else Words(g)
        self.data,loss=fixed.moments(native,u,v)
        self.scale=u.scale*(v.scale if v else u.scale)
        self.error=loss*self.scale
        self.den=fixed.UNIT*self.scale.denominator

    def rows(self,i,j,m,n):
        phase=(m<0).astype(int)+(n<0)
        z=fixed.unpack(self.data[self.idx[i][j],abs(m),abs(n),phase%2])
        # Minus sign of convection is included here.
        f=self.scale.numerator*np.where(phase==0,-1,1).astype(object)
        return z*f[:,None]
