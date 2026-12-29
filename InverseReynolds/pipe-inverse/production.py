"""Propose and verify complete batches for the elevenfold pipe candidate.

The GMRES code supplies candidates only. The proof uses the result of
Check.verify for each batch, and the input coverage and total bounds at
the end. Saved proposals allow repeated checks without rerunning GMRES.
"""
from measure import *
import json
import hashlib
from dataclasses import dataclass,asdict
import time,os,gc,zlib
from pathlib import Path
from src.rig.energy import check
from src.rig.roll import inflate
from collections import defaultdict
from compact_envelopes import load_rows
from fractions import Fraction

HOME=Path(__file__).resolve().parent
SCRATCH=Path('/private/tmp/c11-proof')
PROFILE=HOME.parent/'pipe-compute'/'profiles'/'dyadic16.npz'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def say(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),*args,flush=True)

def link_measurements(p):
    """Interior Legendre coordinates coincide only on identical slabs."""
    rows=load_rows()
    actual=[(Fraction(float(e.l)),Fraction(float(e.r))) for _,e in p.elements
            if e.r>-10 and e.l<6]
    check(actual==[r[:2] for r in rows],"measurement and adjoint panels differ")
    check(len(actual)==30 and len(allrows())==3365,"number of panels or rows")
    for b in parts():
        check(len(b.keys)==len(set(b.keys)),"repeated observation column")
        for (m,n,pol),y,i in b.keys:
            check(abs(m)==b.m and n==b.n and (i!=1 or pol) and i>=0,
                  "observation coordinate tag")
    say('matched',len(actual),'ordinary panels,',len(allrows()),'measurement rows')

def probe_arithmetic(native):
    """Sanity checks on the stated hardware assumptions, including worker code."""
    u=np.array([1.,1.+2.**-52],dtype=np.float64)
    check(np.all(u+2.**-53==[1.,1.+2.**-51]),"expected ties to even")
    tiny=np.full((128,32,1),2.**-1022)
    sub=native(tiny,np.full((1,64),.5))
    check(np.all(sub.view(np.uint64)==2**51),"subnormal output")
    normal=native(sub,np.full((64,1),2.))
    check(np.all(normal==64*tiny),"subnormal input")
    say("binary64 probes passed")

@dataclass(frozen=True)
class Parameters:
    m:int=18
    n:int=21
    l:int=11
    h:int=128
    pad:int=0
    edge:int=21
    extra:int=4
    low:tuple=(3,4)
    sh:float=46.
    atol:float=1.e-9
    rtol:float=1.e-11
    bits:int=46
    def domain(self,p):
        trace_order=40 if self.edge>=40 else 32 if self.edge>=28 else 0
        return trial(p,self.m,self.n,self.l,self.h,edge=self.edge,
                     extra=self.pad,trace_order=trace_order)

settings={
    'test':Parameters(),
    'main':Parameters(),
    'wave':Parameters(m=18,n=21,l=12,edge=16,rtol=2.e-10,atol=4.e-9),
    'mean':Parameters(m=15,n=32,l=13,edge=32,rtol=2.e-10),
    'traces':Parameters(m=5,n=44,l=12,edge=44,rtol=2.e-10),
    'speed':Parameters(rtol=1.e-12,atol=1.e-13,bits=0),
}

def plan(name):
    if name=='test':
        return [0,31,3285,653,1115,2111,2837,3281,
                20,76,200,395,625,652,723,893,
                31,77,121,162,200,341,390,423]
    if name=='speed':
        return [-1]
    ids=[]
    for i,(b,k) in enumerate(allrows()):
        which=('wave' if b.m else ('main' if b.n<12 else 'traces' if b.extra else 'mean'))
        if name==which:ids.append(i)
    return ids

def compress(v,bits):
    """The rounded dyadics, including all dropped entries, define tests."""
    w=np.ascontiguousarray(v.T)
    if bits:
        w=np.rint(np.ldexp(w,bits))
        check(np.max(np.abs(w))<2.**62,'coefficient storage')
        u=w.astype('<i8')
    else:u=w.astype('<f8')
    return zlib.compress(u.tobytes(),2)

def unpack(b,n,g,bits):
    w=np.frombuffer(zlib.decompress(b),'<i8' if bits else '<f8')
    check(w.size==n*g,'column sizes')
    if bits:w=np.ldexp(w.astype('float64'),-bits)
    return np.ascontiguousarray(w.reshape(g,n).T)

def checkpoint(path,v,bits):
    blob=compress(v,bits)
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(blob)
    tmp.replace(path)
    return unpack(blob,*v.shape,bits)

class Run:
    def __init__(self,name,save=SCRATCH,replay=False,workers=2,profile=PROFILE,quarters=True):
        self.p0=monotonic()
        self.cfg=C=settings[name]
        self.name=name
        self.save=Path(save)/name
        self.save.mkdir(exist_ok=True,parents=True)
        self.replay=replay
        self.workers=workers
        self.quarters=quarters
        self.logs=[]
        self.profile=profile
        self.base=self.s=None
        self.refs=[digest(profile),digest(ANALYSIS/"measurements.npz")]
        say("job",name,asdict(C),"replay",replay,"quarters",self.quarters,"files",*self.refs)
        q,c,s,bits=prof.read_dyadic(self.profile,lean=True)
        self.p=p=C.domain(q)
        link_measurements(p)
        self.u=row_map(p)
        say("grid",p.size,"memory",mem())
        self.native=None
        self.check=None
        self.time0=monotonic()

    def verifier(self):
        if self.check is None:
            self.check=Check(self.p,self.profile,self.cfg.extra,True)
            self.native=Planes(self.workers,quarters=self.quarters)
            probe_arithmetic(self.native)
        return self.check

    def solver(self):
        c=self.cfg
        if self.s is None:
            self.base=Base(self.profile,H=c.h,verbose=True)
            self.s=Solver(self.p,self.base,c.low,True,shift=c.sh,ex=16,ez=11,workers=1)
        return self.s

    def generate(self,ids,verbose=True):
        s=self.solver()
        cols=[]
        for i in ids:
            b,a=row(self.u,self.p,i)
            v=s.solve(b,rtol=self.cfg.rtol,atol=self.cfg.atol,restart=36,cycles=5)
            if verbose:say("rhs",i,"missing",round(a,6),"info",s.info,"steps",s.its,
                           "sec",round(s.time,3),"mem",mem())
            cols.append(v)
        return np.stack(cols,axis=1)

    def verify(self,z,ids,debug=False):
        rows=None if ids==[-1] else [allrows()[i] for i in ids]
        job=self.verifier()
        w=job.verify(z,self.native,rows,debug)
        check(np.all(np.isfinite(w)) and np.min(w)>=0,'finite bounds')
        return w

    def run(self,ids,debug=False,verbose=True,again=False,only_solve=False):
        check(1<=len(ids)<=16 and not (min(ids)<0 and ids!=[-1]),"batch size")
        key="_".join(str(i) for i in ids)
        path=self.save/(key+".z")
        t0=monotonic()
        if self.replay or (not again and path.exists()):
            z=unpack(path.read_bytes(),self.p.size,len(ids),self.cfg.bits)
        else:
            z=checkpoint(path,self.generate(ids,verbose),self.cfg.bits)
        t1=monotonic()
        if only_solve:return
        out=self.verify(z,ids,debug)
        rec=dict(name=self.name,ids=ids,profile=self.refs,config=asdict(self.cfg),quarters=self.quarters,
            sha=digest(path),norm=out[0],parts=out[1:].tolist(),bound=float(inflate(sum(out[1:]),10)),
            solve=t1-t0,verify=monotonic()-t1)
        self.logs.append(rec)
        say("CERT",json.dumps(rec,separators=(',',':')))
        (self.save/(key+'.json')).write_text(json.dumps(rec)+'\n')
        scale=np.array([[r["norm"],r["bound"]] for r in self.logs])
        say("subtotal",sum(len(u["ids"]) for u in self.logs),"C~η~",*la.norm(scale,axis=0),
            "seconds",round(monotonic()-self.time0,1),"mem",mem())
        return rec

    def close(self):
        if self.native:self.native.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=settings)
    parser.add_argument("--ids",type=int,nargs="+")
    parser.add_argument("--size",type=int,default=8)
    parser.add_argument("--slice",type=int,nargs=2)
    parser.add_argument("--save",type=Path,default=SCRATCH)
    parser.add_argument("--replay",action='store_true')
    parser.add_argument("--full-transform",action='store_true',
                        help="Use all the physical nodes instead of paired reflection transforms")
    parser.add_argument("--again",action='store_true')
    parser.add_argument("--solve-only",action='store_true')
    parser.add_argument("--debug",action='store_true')
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--quiet",action='store_true')
    opt=parser.parse_args()
    ids=opt.ids if opt.ids else plan(opt.name)
    if opt.slice:ids=ids[slice(*opt.slice)]
    job=Run(opt.name,save=opt.save,replay=opt.replay,workers=opt.workers,
            quarters=not opt.full_transform)
    try:
        for i in range(0,len(ids),opt.size):
            job.run(ids[i:i+opt.size],debug=opt.debug,verbose=not opt.quiet,
                    again=opt.again,only_solve=opt.solve_only)
    finally:
        job.close()

if __name__=="__main__":
    main()

