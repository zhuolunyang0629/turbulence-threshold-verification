from annulus import *
def sample(M,N,L,H,a,b,S,savepath=None,verbose=False):
    t=monotonic()
    n=int(np.ceil(max(abs(a-.75)/.03,abs(b-1.5)/.04,abs(S-165)/18)))
    def f(k):
        return (k*a+(1-k)*.75,k*b+(1-k)*1.5,k*S+(1-k)*165.)
    d=model(3,4,5,H)
    x=start(d)
    xp=x
    for k in np.linspace(0.,1.,n+1):
        ac,bc,Sc=f(k)
        d=model(3,4,5,H,a=ac,b=bc)
        v=d.newton(2*x-xp,Sc,refresh=2)
        xp,x=x,v
    p=model(M,N,L,H,a=a,b=b)
    v=p.transfer(d,x)
    v=p.newton(v,S,refresh=3,verbose=verbose)
    diag=numbers(p,v,S=S,check=verbose)
    print('sample',M,N,L,H,a,b,S,diag,monotonic()-t,flush=True)
    if savepath:
        p.save(savepath,v,S)
    return p,v,diag
if __name__=='__main__':
    sample(*map(int,sys.argv[1:5]),*map(float,sys.argv[5:8]),*sys.argv[8:],verbose=True)
