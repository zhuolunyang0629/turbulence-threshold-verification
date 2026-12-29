// Matrix-free approximation for seeking adjoint tests. Not a proof kernel.
#include <vector>
#include <cmath>
#include <algorithm>
#include <complex>
#include <cstdint>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

static inline void gemm(int m,int k,int n,const double* a,const double* b,double* c) {
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.,a,k,b,n,0.,c,n);
}

struct Parameters {
    int M,N,L,Q,X,Z;
    double a,b,eps;
    const int *loc;
    const double *R,*B,*Xf,*Xb,*Zf,*Zb,*H,*weights,*base,*shift;
    int loM,loN;
};

// phase order is the standard real amplitude order 0,c1,s1,c2,s2, ...
// for the potentials. Transform rows take even axial frequencies before odd.
static inline int posit(int m, int h, int M) {
    return (m & 1) ? (1+2*(M/2)+m-1+h) : (m ? m-1+h : 0);
}

static inline void run_one(const Parameters& d,const double *x,double *y,
                           int nr,int c,double* space) {
    const int M=d.M,N=d.N, nx=2*M+1,nz=2*N+1,L=d.L,Q=d.Q;
    const int X=d.X,Z=d.Z,C=nx*nz,J=N+1,nxy=nx*Q*J;
    const int nq=X*Q*Z;
    const int ne=1+2*(M/2),no=nx-ne;
    const double eps=d.eps;
    double *u=space;
    double *p=u+C*L;
    double *S=p+C*Q*5;
    double *t=S+6*nxy;
    double *g=t+6*nx*Q*Z;
    for(int i=0;i<C*L;++i) {
        int j=d.loc[i];
        u[i]=j<0 ? 0. : x[j*nr+c];
    }
    // For each polarisation store d,d',phi,phi',phi'' at Q radial nodes.
    gemm(C,L,5*Q,u,d.R,p);
    std::fill(S,S+6*nxy,0.);
    for(int m=0;m<=M;++m) {
        const double a=m*d.a;
        const double tau=(m&1)?-1.:1.;
        for(int n=0;n<=N;++n) {
            const double b=n*d.b;
            const double k=(m||n)?std::sqrt(a*a+b*b):1.;
            const int z=n?2*n-1:0;
            const bool pol=n||(m&&!(m&1));
            const bool tor=n||!pol;
            for(int j=0;j<=(int)(m>0);++j) {
                const int b0=(m?2*m-1+j:0)*nz+z;
                const int b1=(m?2*m-j:0)*nz+z;
                int u0=posit(m,j,M);
                const double *r=p+b0*5*Q,*s=p+b1*5*Q;
                const double *h=r+(n?5*Q:0),*l=s+(n?5*Q:0);
                const double a1=j?-a:a;
                for(int q=0;q<Q;++q) {
                    const double J0=d.H[q];
                    const double inv=1./J0;
                    double U=0.,V=0.,W=0.,R=0.,T=0.,D=0.,UX=0.,VX=0.,WX=0.;
                    if(n) {
                        U=(b*r[q]+a1*l[q+3*Q])*(inv/k);
                        V=k*h[q+2*Q]*inv;
                        W=-(tau/k)*(a1*s[q]+b*h[q+3*Q]);
                        R=(b*r[q+Q]+a1*l[q+4*Q])*(inv/k)+eps*inv*U;
                        T=(k*h[q+3*Q]+eps*V)*inv;
                        D=-(tau/k)*(a1*s[q+Q]+b*h[q+4*Q]);
                        UX=(a1*b*s[q]-a*a*h[q+3*Q])*(inv/k);
                        VX=a1*k*l[q+2*Q]*inv;
                        WX=-(tau/k)*(-a*a*r[q]+a1*b*l[q+3*Q]);
                    } else if(pol) {
                        V=k*h[q+2*Q]*inv;
                        U=(a1/k)*l[q+3*Q]*inv;
                        R=((a1/k)*l[q+4*Q]+eps*U)*inv;
                        T=(k*h[q+3*Q]+eps*V)*inv;
                        UX=-a*h[q+3*Q]*inv;
                        VX=a1*k*l[q+2*Q]*inv;
                    } else if(m) {
                        W=r[q]; D=r[q+Q]; WX=a1*s[q];
                    } else {
                        U=r[q]; R=r[q+Q];
                    }
                    double *f=S+(u0*Q+q)*J+n;
                    f[0]=2*UX;
                    f[nxy]=R+VX;
                    f[2*nxy]=-(tau*b*inv)*U+WX;
                    f[3*nxy]=2*T;
                    f[4*nxy]=(-tau*b*V+eps*W)*inv+D;
                    f[5*nxy]=2*(tau*b*W-eps*V)*inv;
                }
            }
        }
    }

    constexpr int parity[6]={0,0,1,0,1,0};
    for(int f=0;f<6;f++) {
        const double* z=S+f*nxy;
        double* out=t+f*nx*Q*Z;
        int pi=parity[f];
        gemm(ne*Q,J,Z,z,d.Zf+pi*J*Z,out);
        if(no) gemm(no*Q,J,Z,z+ne*Q*J,d.Zf+(1-pi)*J*Z,out+ne*Q*Z);
        gemm(X,nx,Q*Z,d.Xf,out,g+f*nq);
    }
    const double *base=d.base;
    for(int i=0;i<nq;++i) {
        const double r=base[i],v=base[i+nq],w=base[i+2*nq];
        double xx=g[i],xy=g[i+nq],xz=g[i+2*nq],yy=g[i+3*nq],
               yz=g[i+4*nq],zz=g[i+5*nq];
        g[i]=-(xx*r+xy*v+xz*w);
        g[i+nq]=-(xy*r+yy*v+yz*w);
        g[i+2*nq]=-(xz*r+yz*v+zz*w);
    }
    for(int f=0;f<3;f++) {
        double* z=S+f*nxy;
        const int pi=parity[f];
        gemm(nx,X,Q*Z,d.Xb,g+f*nq,t);
        gemm(ne*Q,Z,J,t,d.Zb+pi*J*Z,z);
        if(no) gemm(no*Q,Z,J,t+ne*Q*Z,d.Zb+(1-pi)*J*Z,z+ne*Q*J);
    }
    // Project on tests, multiplying by J for physical w and the mean.
    if(d.shift) {
        for(int m=1;m<=M;++m) {
            double a=m*d.a,tau=(m&1)?-1.:1.;
            for(int n=(m<=d.loM?d.loN+1:0);n<=N;++n) {
                double b=n*d.b,k=std::sqrt(a*a+b*b);
                int z=n?2*n-1:0;
                for(int j=0;j<2;++j) {
                    int b0=(2*m-1+j)*nz+z,b1=(2*m-j)*nz+z;
                    const double *r=p+b0*5*Q,*s=p+b1*5*Q;
                    const double *h=r+(n?5*Q:0),*l=s+(n?5*Q:0);
                    int u0=posit(m,j,M);
                    double a1=j?-a:a;
                    for(int q=0;q<Q;++q) {
                        double *f=S+(u0*Q+q)*J+n;
                        double c=a*d.shift[q];
                        if(n || !(m&1)) {
                            f[0]-=c*(b*r[q]+a1*l[q+3*Q])/(k*d.H[q]);
                            f[nxy]-=c*k*h[q+2*Q]/d.H[q];
                        }
                        if(n)f[2*nxy]+=c*tau/k*(a1*s[q]+b*h[q+3*Q]);
                        else if(m&1)f[2*nxy]-=c*r[q];
                    }
                }
            }
        }
    }
    std::fill(p,p+C*Q*3,0.);
    for(int m=0;m<=M;++m) {
        const double a=m*d.a;
        const double tau=(m&1)?-1.:1.;
        for(int n=0;n<=N;++n) {
            const double b=n*d.b;
            const double k=(m||n)?std::sqrt(a*a+b*b):1.;
            const int z=n?2*n-1:0;
            const bool pol=n||(m&&!(m&1));
            for(int j=0;j<=(int)(m>0);++j) {
                const int b0=(m?2*m-1+j:0)*nz+z;
                const int u0=posit(m,j,M);
                const int u1=posit(m,m?1-j:0,M);
                double *r=p+b0*3*Q;
                const double a1=j?-a:a;
                for(int q=0;q<Q;++q) {
                    const double J0=d.H[q];
                    const double *f=S+(u0*Q+q)*J+n;
                    const double *f1=S+(u1*Q+q)*J+n;
                    const double h=d.weights[q];
                    if(n) {
                        r[q]=h/k*(b*f[0]+a1*tau*J0*f1[2*nxy]);
                        r[q+4*Q]=h*k*f[nxy];
                        r[q+5*Q]=-h/k*(a1*f1[0]+tau*b*J0*f[2*nxy]);
                    } else if(pol) {
                        r[q+Q]=h*k*f[nxy];
                        r[q+2*Q]=-h*(a1/k)*f1[0];
                    } else if(m) {
                        r[q]=h*J0*f[2*nxy];
                    } else {
                        r[q]=h*J0*f[0];
                    }
                }
            }
        }
    }
    gemm(C,3*Q,L,p,d.B,u);
    for(int i=0;i<C*L;++i) {
        const int j=d.loc[i];
        if(j>=0) y[j*nr+c]+=u[i];
    }
}

extern "C" int angle_action(int count,const Parameters* config,const double *x,
                            double *y,int nr,int lo,int step) {
    long size=0;
    for(int k=0;k<count;++k) {
        auto d=config[k];
        const long nx=2*d.M+1, nz=2*d.N+1, c=nx*nz;
        const long need=c*d.L+5*c*d.Q+6*d.Q*(nx*(d.N+1)+nx*d.Z+d.X*d.Z);
        size=std::max(size,need);
    }
    std::vector<double> space(size);
    for(int k=0;k<count;++k)
        for(int i=lo;i<nr;i+=step)
            run_one(config[k],x,y,nr,i,space.data());
    return 0;
}

// Complex modal pencils to precondition all but the lowest angular harmonics.
struct Pencil {
    int count,n,r;
    const int *I;
    const double *F,*R,*B;
};

template<int H>
static inline void cmul(int n,int m,const double *f,const double *x,double *y,
                        const double sign=1.,const bool add=false) {
    for(int i=0;i<n;++i) {
        double z[2*H]={0.};
        for(int j=0;j<m;++j) {
            double a=f[2*(i*m+j)],b=f[2*(i*m+j)+1];
            for(int s=0;s<H;++s) {
                double c=x[(2*j)*H+s],d=x[(2*j+1)*H+s];
                z[s]+=a*c-b*d;
                z[s+H]+=a*d+b*c;
            }
        }
        for(int j=0;j<2*H;++j)
            y[i*2*H+j]=(add?y[i*2*H+j]:0.)+sign*z[j];
    }
}

template<int H>
static inline void compute(const Pencil *loc, int count,
                           const double *x,double *y,int nr,int kind) {
    double u[2*H*200],v[2*H*200];
    for(int j=0;j<count;++j) {
        const Pencil& d=loc[kind==2 ? count-1-j : j];
        int n=d.n,r=d.r,m=n+r;
        if(kind==2 && !r) continue;
        for(int b=0;b<d.count;++b) {
            const int *I=d.I+2*m*b;
            for(int i=0;i<2*m;++i)
                for(int s=0;s<H;++s)
                    u[H*i+s]=I[i]>=0 ? x[nr*I[i]+s] : 0.;
            if(kind==0) {
                cmul<H>(n,n,d.F+(size_t)2*n*n*b,u,v);
            } else if(kind==1) {
                cmul<H>(n,n,d.F+(size_t)2*n*n*b,u,v);
                if(r) {
                    std::copy(u+2*n*H,u+2*m*H,v+2*n*H);
                    cmul<H>(r,n,d.B+(size_t)2*r*n*b,v,v+2*n*H,-1.,true);
                }
            } else {
                std::copy(u,u+2*n*H,v);
                cmul<H>(n,r,d.R+(size_t)2*r*n*b,u+2*n*H,v,-1.,true);
                m=n;
            }
            int q=kind==2 ? n:n+r;
            for(int i=0;i<2*q;++i)
                if(I[i]>=0)
                    for(int s=0;s<H;++s) {
                        auto &t=y[nr*I[i]+s];
                        t=(kind==0?t:0.)+v[i*H+s];
                    }
            m=n+r;
        }
    }
}

extern "C" int precondition(const Pencil *loc, int count,
                             const double *x,double *y,int nr,int kind) {
    int start=kind==0?0:1,stop=kind==0?0:2;
    for(int j=start;j<=stop;++j) {
        int h=0;
        for(; h+8<=nr;h+=8)compute<8>(loc,count,x+h,y+h,nr,j);
        if(h+4<=nr) {compute<4>(loc,count,x+h,y+h,nr,j);h+=4;}
        if(h+2<=nr) {compute<2>(loc,count,x+h,y+h,nr,j);h+=2;}
        if(h<nr) compute<1>(loc,count,x+h,y+h,nr,j);
    }
    return 0;
}
