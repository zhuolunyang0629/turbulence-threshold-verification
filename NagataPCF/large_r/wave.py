"""Numerics for the scaled 3-D problem at fixed kappa, including P=0.

Here X=alpha*x, kappa=alpha*R, P=alpha**2, c=alpha*c_phys, o=Omega/alpha,
and the total velocity is ((kappa*y+W)/alpha,V,Z).  Only the shift
reflection is imposed unless the half-turn coordinates are selected.
No interval inequalities are tested in this module.
"""
import numpy as np
from scipy.fft import next_fast_len
import scipy.linalg as la
from src.pcf.spectral import Spectral,padded
from src.pcf.harmonic import Mode


class Wave(Spectral):
    def __init__(self,M,N,L,P=0.,beta=1.5,workers=1):
        self.anti=False
        self.P,self.beta,self.workers=P,beta,workers
        self.M,self.N,self.L=self.shape=M,N,L
        self.grid=(2*M+1,2*N+1,L)
        self.coeff=M+1,2*N+1,L
        self.size=int(np.prod(self.grid))
        d=Mode(0,N,L,cell=(1.,beta))
        self.y,self.w=d.y,d.w
        self.nx=next_fast_len(3*M+1,real=True)
        self.nz=next_fast_len(3*N+1)
        self.p=np.arange(M+1.)[:,None,None]
        self.q=d.q[None,:,None]
        self.neg=(-1.)**np.arange(M+1)
        self.sqrt=np.sqrt(np.array([1]+[2]*M))[:,None,None]
        self.mu=d.mult[None,:,None]
        self.tor,self.pol=d.block[:2]
        self.basis=np.stack(d.val+d.dy)
        self.tests=self.basis*self.w[None,:,None]
        self.vectors=np.zeros((3,M+1,N+1,3),complex)
        self.duals=self.vectors.copy()
        self.n0p=(np.arange(M+1)%2==0)&(np.arange(M+1)>0)
        j=np.arange(L)
        def gram(a):
            return a.T@(self.w[:,None]*a)
        D,T,E=map(gram,d.val)
        B=gram(d.dy[0]);H=gram(d.dy[2])
        B=np.diag(B.diagonal())
        H=np.diag(H.diagonal())
        G=np.empty((M+1,2*N+1,L,L))
        for m in range(M+1):
            for n in range(N+1):
                q=n*beta
                k=q*q+P*m*m
                if n:
                    z=1j if m else 1.
                    self.vectors[0,m,n]=[z,0.,-z*m/q]
                    self.duals[0,m,n]=[z,0.,-z*P*m/q]
                    self.vectors[1,m,n]=self.duals[1,m,n]=[0.,k/q,0.]
                    self.vectors[2,m,n]=[1j*P*m/q,0.,1j]
                    self.duals[2,m,n]=[1j*m/q,0.,1j]
                    G[m,2*n]=2*(k/q**2)*(B+k*D)
                    G[m,2*n-1]=2*(k/q**2)*(H+2*k*E+k*k*T)
                elif self.n0p[m]:
                    self.vectors[1,m,0,1]=m
                    self.duals[1,m,0,1]=m*P
                    self.vectors[2,m,0,0]=self.duals[2,m,0,0]=1j
                    G[m,0]=H+2*k*E+k*k*T
                else:
                    self.vectors[0,m,0]=self.duals[0,m,0]=[0.,0.,-1j] if m else [1.,0.,0.]
                    G[m,0]=B+k*D
        phase=(np.arange(L)[:,None]-np.arange(L))%2
        G*=1-phase
        self.R=np.linalg.cholesky(G).swapaxes(-2,-1).copy()
        self.Ri=np.linalg.inv(self.R)
        self.tx,self.tz=self.vectors[0,:,:,[0,2],None]
        self.py=self.vectors[1,:,:,1,None]
        self.px,self.pz=self.vectors[2,:,:,[0,2],None]
        self.dx0,self.dz0=self.duals[0,:,:,[0,2],None]
        self.dy1=self.duals[1,:,:,1,None]
        self.dx2,self.dz2=self.duals[2,:,:,[0,2],None]
        m=((1+np.arange(2*M+1))//2)[:,None,None]
        n=((1+np.arange(2*N+1))//2)[None,:,None]
        imag=((m!=0)&(np.arange(2*M+1)[:,None,None]%2==0))
        tor=(np.arange(2*N+1)[None,:,None]%2==0)&((n>0)|(m%2==1))
        self.Hmask=((m+n+1+j+imag+((m>0)&tor))%2==0).ravel()
        self.Hid=np.flatnonzero(self.Hmask)
        self.m=np.broadcast_to(m,self.grid).ravel()
        self.odd=self.m%2==1

    def project(self,f,df=None):
        def term(a,j):
            d,t,dt=self.tests[j:j+3]
            tor=(self.dx0.conj()*a[0]+self.dz0.conj()*a[2])@d
            pol=(self.dx2.conj()*a[0]+self.dz2.conj()*a[2])@dt+self.dy1*(a[1]@t)
            return tor,pol
        tor,pol=term(f,0)
        if df is not None:
            td,pd=term(df,3)
            tor+=td
            pol+=pd
        z=np.empty(self.coeff,complex)
        z[:,::2]=tor*self.mu
        z[:,1::2]=pol[:,1:]*2.
        z[:,0]+=pol[:,0]
        return self.dual(z)

    def rotation(self,u):
        return self.project((-self.P*u[1],u[0],0.))

    def state(self,x,c=0.,o=0.,K=112.5):
        u,U=self.fields(x)
        U[0]+=(K*self.y-c)[:,None,None]
        do=self.rotation(u)
        f=x+self.div(U,u,0.)+o*do
        def action(v):
            h,V=self.fields(v)
            return v+self.div(U,h,0.,V)+o*self.rotation(h)
        dc=self.project([-1j*self.p*z for z in u])
        return f,action,dc,do

    def physical(self,raw,alpha):
        """From original Spectral raw variables (at frequency alpha)."""
        q=self.q.ravel()
        m=self.p.ravel()
        pivot=np.maximum(m[:,None]*alpha,q[None,:])
        r=np.ones(self.coeff[:2])
        r[:,1::2]=q[1:]/pivot[:,1:]
        r[:,2::2]=alpha*r[:,1::2]
        r[0,0]=alpha
        r[self.n0p,0]=alpha
        return self.white(padded(raw,self.coeff)*r[:,:,None])

    def transfer(self,x,old):
        """Keep W and V fixed in nonzero spanwise modes as P varies."""
        a=padded(old.raw(x),self.coeff)
        m,q=self.p,self.q[:,1:]
        k=q*q+self.P*m*m
        oldk=q*q+old.P*m*m
        b=a[:,1::2].copy()
        a[:,1::2]*=oldk/k
        # A toroidal column uses i and a poloidal one i*P*m/q t'.
        # Restore the difference in W using the adjacent d indices.
        e=(old.P*b-self.P*a[:,1::2])*(m/q)
        a[:,2::2,1:]+=e[:,:,:-1]
        return self.white(a)

    def diagnostics(self,x,K=112.5):
        u,v,w=self.profiles(self.raw(x))
        mu=self.mu*self.sqrt**2
        def rms(q):
            return np.sqrt((mu*abs(q)**2).sum(axis=1)@self.w)
        e=rms(u)
        a=np.hypot(rms(v),rms(w))
        tr=1.-self.w@((mu*(u.conj()*v).real).sum((0,1)))/K
        return tr,la.norm(e[1:])/K,e/K,a

    def shape_field(self,x,s):
        """Profiles at specified real or complex wall points."""
        from large_r.linear import primitives
        c=self.raw(x)
        def at(f):
            d,t,dt=f
            tor=c[:,self.tor]@d.T
            pol=c[:,self.pol]
            dp=pol@dt.T
            return np.stack((self.tx*tor+self.px*dp,self.py*(pol@t.T),
                             self.tz*tor+self.pz*dp),axis=2)
        return tuple(at(f) for f in primitives(s,self.L))


class Dense:
    """Numerical projected velocity derivative, optional half-turn restriction."""
    def __init__(self,d,half=True):
        self.d=d
        M,N,L=d.shape
        self.half=half
        tests=[]
        trials=[]
        for m in range(M+1):
            for n in range(N+1):
                for k in range(3):
                    v=d.vectors[k,m,n]
                    t=d.duals[k,m,n]
                    p=2*n-int(n and k!=0)
                    b=m*(2*N+1)+p
                    if np.any(t):
                        tests.append((m,n,b,k,(1+(n!=0))*t.conj()))
                    if not np.any(v):
                        continue
                    for i in ([m,-m] if m else [m]):
                        for j in ([n,-n] if n else [n]):
                            z=v.conj() if i<0 else v.copy()
                            if (i<0)!=(j<0):
                                z*=(-1)**m
                                z[2]*=-1
                            trials.append((i,j,b,k,z))
        self.length=(M+1)*(2*N+1)
        self.groups=[]
        f=d.basis
        for s in range(3):
            for t in range(3):
                pairs=[(a,b,(m-i)%(2*M+1)*(2*N+1)+(n-j)%(2*N+1),i,j,u,v)
                       for m,n,a,h,u in tests if h==s for i,j,b,l,v in trials if l==t
                       and abs(m-i)<=M and abs(n-j)<=N]
                if not pairs:
                    continue
                a,b,k,i,j,u,v=map(np.array,zip(*pairs))
                h=k//(2*N+1)
                n=k%(2*N+1)
                p=np.where(h<=M,h,h-2*M-1)
                q=d.beta*np.where(n<=N,n,n-2*N-1)
                g=(u*v).sum(1)
                c=np.c_[1j*(p*v[:,0]+q*v[:,2])[:,None]*u+
                        1j*g[:,None]*np.stack([i,0*i,d.beta*j],1),
                        v[:,1:2]*u,g,u[:,1]*v[:,0]-d.P*u[:,0]*v[:,1]]
                def wt(a):
                    return (d.w[:,None,None]*f[s][:,:,None]*a[:,None,:]).reshape(len(d.y),-1)
                prod,dp=wt(f[t]),wt(f[t+3])
                row=(i<0).astype(int)*self.length**2+a*self.length+b
                self.groups.append((prod,dp,k,c,row))

    def complex_derivative(self,x,c=0.,o=0.,K=112.5):
        d=self.d
        M,N,L=d.shape
        raw=d.raw(x)
        u=np.zeros((2,2*M+1,2*N+1,3,len(d.y)),complex)
        for h in (0,1):
            r=np.array(d.profiles(raw,derivative=bool(h))).transpose(1,2,0,3)
            u[h,:M+1,:N+1]=r
            for m in range(M+1):
                if N:
                    u[h,m,-N:]=u[h,m,N:0:-1]*((-1)**m*np.array([1.,1.,-1.]))[:,None]
                if m:
                    u[h,-m]=u[h,m,-np.arange(2*N+1)].conj()
        u[0,0,0,0]+=K*d.y-c
        u[1,0,0,0]+=K
        y=u.transpose(1,2,0,3,4).reshape(-1,6,len(d.y))
        r=np.zeros((len(y),1,len(d.y)))
        r[0]=o
        z=np.concatenate([y,r],1)
        A=np.zeros((2*self.length**2,L*L),complex)
        for prod,dp,k,coeff,rows in self.groups:
            h=z@prod
            v=np.concatenate([h[:,:6],y[:,1:2]@dp,h[:,6:]],axis=1)
            for i in range(0,len(k),512):
                ix=slice(i,i+512)
                q=(coeff[ix,None,:]@v[k[ix]])[:,0]
                np.add.at(A,rows[ix],q)
        A=A.reshape(2,self.length,self.length,L,L)
        # Transform in both arguments, and include streamwise multiplicity.
        S=d.Ri.reshape(-1,L,L)
        mu=np.repeat(d.sqrt[:,0,0],2*N+1)
        for i in range(2):
            A[i]=S.swapaxes(1,2)[:,None]@A[i]@S[None,:]
            A[i]*=(mu[:,None]/mu)[...,None,None]
        return A.transpose(0,1,3,2,4).reshape(2,self.length*L,-1)

    def matrix(self,x,c=0.,o=0.,K=112.5):
        d=self.d
        A,B=self.complex_derivative(x,c,o,K)
        idx=d.Hid if self.half else np.arange(d.size)
        m=d.m[idx]
        n=(2*d.N+1)*d.L
        ix=idx%n+m*n
        im=(m>0)&((idx//n)%2==0)
        out=np.empty((len(idx),len(idx)))
        for p in (False,True):
            for q in (False,True):
                sel=np.ix_(ix[im==p],ix[im==q])
                r=A[sel]+(-1 if q else 1)*B[sel]
                z=(r.real if p==q else r.imag*(1 if p else -1))
                out[np.ix_(im==p,im==q)]=z
        out.flat[::len(idx)+1]+=1.
        return out
