"""Propose untrusted dual solutions for the archived energy measurements."""
from solve import *
from dual import Check,Planes
import sys
import argparse
ANALYSIS=Path(__file__).resolve().parents[1]/"pipe-analysis"
sys.path.insert(0,str(ANALYSIS))
from compact_observations import load_blocks
from collections import Counter

@lru_cache(None)
def parts():
    return load_blocks(ANALYSIS/"measurements.npz")

@lru_cache(None)
def allrows():
    return [(blk,k) for blk in parts() for k in range(len(blk.P))]

def ids_for(keys):
    pos={(int(blk.m),int(blk.n),k,blk.extra):i for i,(blk,k) in enumerate(allrows())}
    return [pos[tuple(key)] for key in keys]

def row(u,p,idx):
    b=np.zeros(p.size)
    if idx<0:
        b[p.phase]=1.
        return b,0.
    block,j=allrows()[idx]
    ids=index(u,block.keys)
    keep=ids>=0
    assert len(set(ids[keep]))==sum(keep)
    b[ids[keep]]=block.P[j,keep]
    return b,la.norm(block.P[j,~keep])

def summary():
    p=parts()
    start=0
    for b in p:
        a=np.linalg.norm(b.P,axis=1)
        print(start,(b.m,b.n,b.extra),b.P.shape,len(b.keys),max(l[2] for l in b.keys),a.max().round(4),a.min().round(4))
        start+=len(a)
    print("total",start,len(p),Counter(b.m for b,k in allrows()))
    
def propose(base,p,ids,name,low=(3,4),atol=1.e-9,rtol=3.e-12,**kw):
    s=Solver(p,base,low,True,**kw)
    u=row_map(p)
    Z=[]
    for i in ids:
        b,a=row(u,p,i)
        print("row",i,"rhs",la.norm(b),"missing",a,flush=True)
        v=s.solve(b,rtol=rtol,atol=atol,restart=48,cycles=5,verbose=True)
        Z.append(v)
        np.savez(name,z=np.stack(Z,axis=1),ids=np.array(ids[:len(Z)],int))
    return np.stack(Z,axis=1)

def first():
    keys=[(0,0,0,False),(0,1,0,False),(0,1,0,True),(1,1,0,False),
           (2,2,0,False),(5,6,0,False),(9,2,0,False),(15,2,0,False)]
    ids=ids_for(keys)
    name="/private/tmp/c11-test1.npz"
    H=128.
    base=Base("dyadic16",H=H,verbose=True)
    p=trial(base.p,18,21,11,H,edge=21)
    usage(p)
    print(ids,flush=True)
    v=propose(base,p,ids,name,ex=16,ez=11,workers=1)
    del base
    do_check(p,"dyadic16",ids,v)
    
def do_check(p,base,ids,v,extra=4,batch=1):
    job=Check(p,base,extra,True)
    native=Planes(2)
    try:
        for i in range(0,len(ids),batch):
            bs=ids[i:i+batch]
            rows=[allrows()[j] for j in bs]
            print("checking",bs,flush=True)
            out=job.verify(v[:,i:i+batch],native,rows,debug=True)
            print("result",bs,*out,flush=True)
    finally:
        native.close()

if __name__=="__main__":
    if len(sys.argv)>1:summary()
    else:first()

