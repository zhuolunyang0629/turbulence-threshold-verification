/* Two orthogonal horizontal transforms with the contraction in between.
 * Each job handles one wall node and at most eight adjacent columns.
 * The optional symmetry split reorders rows and uses signed sums.
 */
#include <float.h>
#include <stdlib.h>
#include <string.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "binary64 expressions required"
#endif
#ifdef __FAST_MATH__
#error "do not use fast math"
#endif

#define LANES 8
#define ROWS 6

/* C=A B, where A is m by k and B is k by 8*n. */
static void rows(int m, int k, int n, const double *a, const double *b,
                 double *restrict c) {
    int stride=LANES*n;
    int i=0;
    for (; i+ROWS<=m; i+=ROWS) {
        for (int j=0; j<stride; j+=LANES) {
            double r[ROWS][LANES]={{0.}};
            for (int l=0; l<k; ++l)
                for (int t=0; t<ROWS; ++t)
                    for (int h=0; h<LANES; ++h)
                        r[t][h]+=a[(i+t)*k+l]*b[l*stride+j+h];
            for (int t=0; t<ROWS; ++t)
                for (int h=0; h<LANES; ++h)
                    c[(i+t)*stride+j+h]=r[t][h];
        }
    }
    for (; i<m; ++i)
        for (int j=0; j<stride; j+=LANES) {
            double r[LANES]={0.};
            for (int l=0; l<k; ++l)
                for (int h=0; h<LANES; ++h)
                    r[h]+=a[i*k+l]*b[l*stride+j+h];
            for (int h=0; h<LANES; ++h) c[i*stride+j+h]=r[h];
        }
}

/* For multiplication by i^phase, even phases keep the channel and
 * odd phases exchange real and imaginary parts. */
static double sign(int phase, int channel) {
    return ((phase+1-channel)%4)<2 ? 1. : -1.;
}

#ifdef PCF_QUARTERS
#include "quarters.h"
#else
static void to_grid(int m, int n, int x, int z, int mode, int phase,
                    int s, int k, int t, int r, int at, int width,
                    const double *u, const double *X, const double *Z,
                    double *g, double *tmp, double *f) {
    int l=2*m-1;
    for (int p=0; p<m; ++p) {
        int odd=(mode&2) ? (mode&1) : (mode+p)%2;
        int d=phase+odd;
        for (int j=0; j<1+(p>0); ++j) {
            int src=j^(d%2), row=p ? 2*p-1+j : 0;
            for (int q=0; q<n; ++q) {
                const double *a=u+(((((size_t)p*n+q)*6+s)*k+t)*2+src)*r+at;
                for (int h=0; h<width; ++h) tmp[q*LANES+h]=sign(d,j)*a[h];
                for (int h=width; h<LANES; ++h) tmp[q*LANES+h]=0.;
            }
            rows(z,n,1,Z+odd*z*n,tmp,g+row*z*LANES);
        }
    }
    rows(x,l,z,X,g,f);
}

static void from_grid(int m, int n, int x, int z, int mode, int phase,
                      int s, int k, int t, int r, int at, int width,
                      const double *w, const double *X, const double *Z,
                      double *g, double *tmp, double *out) {
    rows(2*m-1,x,z,X,w,g);
    for (int p=0; p<m; ++p) {
        int odd=(mode&2) ? (mode&1) : (mode+p)%2;
        int d=(4-phase-odd)%4;
        for (int j=0; j<2; ++j) {
            int src=j^(d%2), row=p ? 2*p-1+src : 0;
            if (!p && src) memset(tmp,0,n*LANES*sizeof(double));
            else rows(n,z,1,Z+odd*n*z,g+row*z*LANES,tmp);
            for (int q=0; q<n; ++q) {
                double *a=out+(((((size_t)p*n+q)*3+s)*k+t)*2+j)*r+at;
                for (int h=0; h<width; ++h) a[h]=sign(d,j)*tmp[q*LANES+h];
            }
        }
    }
}

#endif

static void subtract(int x, int z, int k, int t, int i, int j, int spanwise,
                     const double *f, const double *base, const double *change, double *w) {
    int n=x*z, h=n/2;
    w+=i*n*LANES;
    for (int p=0; p<n; ++p) {
        double b=base[(j*n+p)*k+t];
        for (int a=0; a<LANES; ++a) w[p*LANES+a]-=b*f[p*LANES+a];
    }
    if (change && spanwise) {
        int si=1-2*(i==2), sj=1-2*(j==2);
        for (int q=0; q<h; q+=z) {
            for (int p=q; p<q+z; ++p) {
                int other=h+q+(q+z-1-p);
                double b=change[(j*h+p)*k+t];
                for (int a=0; a<LANES; ++a) {
                    double y=b*(f[p*LANES+a]+si*sj*f[other*LANES+a]);
                    w[p*LANES+a]-=y;
                    w[other*LANES+a]+=si*y;
                }
            }
        }
    } else if (change) {
        for (int p=0; p<h; ++p) {
            double b=change[(j*h+p)*k+t];
            for (int a=0; a<LANES; ++a) {
                double y=b*(f[p*LANES+a]+f[(h+p)*LANES+a]);
                w[p*LANES+a]-=y;
                w[(h+p)*LANES+a]+=y;
            }
        }
    }
}

/* m,n and u,v count the nonnegative horizontal modes at test and trial.
 * Grid sizes are x,z. A null change means the undivided operator.
 */
int planes(int m, int n, int u, int v, int x, int z, int k, int r, int anti, int spanwise,
           const double *X, const double *Z, const double *Xt, const double *Zt,
           const double *base, const double *change, const double *strain,
           double *out, int id, int threads) {
    size_t plane=(size_t)x*z*LANES;
#ifdef PCF_QUARTERS
    size_t scratch=(size_t)(4+4*(x/4+1))*z*LANES;
#else
    size_t scratch=z*LANES;
#endif
    double *tmp=malloc((5*plane+scratch)*sizeof(double));
    if (!tmp) return 1;
    double *g=tmp+scratch, *f=g+plane, *w=f+plane;
    int span=(r+LANES-1)/LANES;
    for (int job=id; job<k*span; job+=threads) {
        int t=job/span, at=(job%span)*LANES, width=r-at;
        if (width>LANES) width=LANES;
        memset(w,0,3*plane*sizeof(double));
        int s=0;
        for (int i=0; i<3; ++i)
            for (int j=i; j<3; ++j,++s) {
                int mode=(i==2)^(j==2)^anti, phase=(i==1)^(j==1);
                to_grid(m,n,x,z,mode,phase,s,k,t,r,at,width,strain,X,Z,g,tmp,f);
                subtract(x,z,k,t,i,j,spanwise,f,base,change,w);
                if (i!=j) subtract(x,z,k,t,j,i,spanwise,f,base,change,w);
            }
        for (int i=0; i<3; ++i)
            from_grid(u,v,x,z,(i==2)^anti,i!=1,i,k,t,r,at,width,
                      w+i*plane,Xt,Zt,g,tmp,out);
    }
    free(tmp);
    return 0;
}
