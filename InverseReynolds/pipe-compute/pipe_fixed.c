/* Adapted from NagataPCF/src/rig/fixed.c. Only the fixed scale changes. */
/*
 * Integer transforms with unit h = 2^(-120). Input words are signed
 * little-endian 128-bit integers. Every multiply (and half) truncates
 * toward zero. No wraparound may be used as a value.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__ || CHAR_BIT != 8
#error "little-endian bytes required"
#endif
typedef __int128 Z;
typedef unsigned __int128 U;
typedef struct { Z x, y; } Pair;
_Static_assert(sizeof(Z)==16 && sizeof(Pair)==32, "word sizes");

static inline Z add(Z x, Z y, int *bad) {
    Z z;
    *bad |= __builtin_add_overflow(x,y,&z);
    return z;
}
static inline Z sub(Z x, Z y, int *bad) {
    Z z;
    *bad |= __builtin_sub_overflow(x,y,&z);
    return z;
}
static inline U mag(Z x) {
    return x<0 ? 0-(U)x : (U)x;
}
static inline Z mul(Z x, Z y, int *bad) {
    U a=mag(x), b=mag(y);
    U ah=a>>64, al=(uint64_t)a, bh=b>>64, bl=(uint64_t)b;
    /* Product in base 2^64. The discarded word has no effect after
       shifting by 120. mid and top fit even at magnitude 2^127. */
    U mid=ah*bl+al*bh+((al*bl)>>64);
    U top=ah*bh+(mid>>64);
    if (top>>119) {
        *bad=1;
        return 0;
    }
    Z q=(Z)((top<<8)|((uint64_t)mid>>56));
    return ((x<0)!=(y<0)) ? -q : q;
}

int fixed_mm(int m, int k, int n, const Z *a, const Z *b, Z *c, int thread, int step) {
    int bad=0;
    for (int i=thread; i<m; i+=step) {
        Z *d=c+(size_t)i*n;
        memset(d,0,n*sizeof(Z));
        for (int j=0; j<k; ++j) {
            Z f=a[(size_t)i*k+j];
            if (!f) continue;
            for (int r=0; r<n; ++r)
                d[r]=add(d[r],mul(f,b[j*n+r],&bad),&bad);
        }
    }
    return bad;
}

/* Both transforms start with bit reversal. Positive exponential to
   values, negative exponential with 1/2 per level to coefficients. */
static void line(Pair *a, int n, int jump, const Pair *roots, int order,
                 int inverse, int *bad) {
    int j=0;
    for (int i=1; i<n; ++i) {
        int bit=n/2;
        while (j&bit) { j^=bit; bit/=2; }
        j^=bit;
        if (i<j) {
            Pair t=a[i*jump];
            a[i*jump]=a[j*jump];
            a[j*jump]=t;
        }
    }
    for (int len=2; len<=n; len*=2)
        for (int base=0; base<n; base+=len)
            for (int i=0; i<len/2; ++i) {
                Pair *l=a+(base+i)*jump, *r=l+len/2*jump;
                Pair w=roots[i*(order/len)];
                if (inverse) w.y=sub(0,w.y,bad);
                Z re=sub(mul(r->x,w.x,bad),mul(r->y,w.y,bad),bad);
                Z im=add(mul(r->x,w.y,bad),mul(r->y,w.x,bad),bad);
                r->x=sub(l->x,re,bad);
                r->y=sub(l->y,im,bad);
                l->x=add(l->x,re,bad);
                l->y=add(l->y,im,bad);
                if (inverse) {
                    r->x/=2; r->y/=2; l->x/=2; l->y/=2;
                }
            }
}

static void plane(Pair *a, int nx, int nz, const Pair *w, int inverse, int *bad) {
    int p=nx>nz?nx:nz;
    for (int x=0; x<nx; ++x) line(a+x*nz,nz,1,w,p,inverse,bad);
    for (int z=0; z<nz; ++z) line(a+z,nx,nz,w,p,inverse,bad);
}

static inline Pair flip(Pair v, int negate, int conj, int *bad) {
    if (negate) v.x=sub(0,v.x,bad);
    if (negate!=conj) v.y=sub(0,v.y,bad);
    return v;
}

static void velocity(int m, int n, int k, int nx, int nz, const Pair *w,
                     const Z *a, int anti, int j, Z *v, Pair *buf, int *bad) {
    int count=nx*nz;
    for (int f=0; f<3; ++f) {
        memset(buf,0,count*sizeof(Pair));
        for (int p=0; p<=m; ++p)
            for (int q=0; q<=n; ++q) {
                int s=(anti==2) ? (f==2) : ((p+anti+(f==2))&1);
                int i=((f*(m+1)+p)*(n+1)+q)*2*k+j;
                Pair z={a[i],a[i+k]};
                buf[p*nz+q]=z;
                if (q) buf[p*nz+nz-q]=flip(z,s,0,bad);
                if (p) {
                    buf[(nx-p)*nz+(q?nz-q:0)]=flip(z,0,1,bad);
                    if (q) buf[(nx-p)*nz+q]=flip(z,s,1,bad);
                }
            }
        plane(buf,nx,nz,w,0,bad);
        for (int i=0; i<count; ++i) v[f*count+i]=buf[i].x;
    }
}

/* Six entries of u tensor u, or u tensor v + v tensor u when b!=NULL.
   The node index is contiguous in all input and output tensors. */
int fixed_flux(int m, int n, int k, int nx, int nz, const Pair *w,
               const Z *a, int sa, const Z *b, int sb, Z *out, int thread, int step) {
    int bad=0, count=nx*nz;
    Pair *buf=malloc(count*sizeof(Pair));
    Z *u=malloc((b?6:3)*count*sizeof(Z));
    if (!buf || !u) { free(buf); free(u); return 2; }
    Z *v=b?u+3*count:u;
    for (int j=thread; j<k && !bad; j+=step) {
        velocity(m,n,k,nx,nz,w,a,sa,j,u,buf,&bad);
        if (b) velocity(m,n,k,nx,nz,w,b,sb,j,v,buf,&bad);
        int s=0;
        for (int p=0; p<3; ++p)
            for (int q=p; q<3; ++q,++s) {
                for (int i=0; i<count; ++i) {
                    Z t=mul(u[p*count+i],v[q*count+i],&bad);
                    if (b) t=add(t,mul(v[p*count+i],u[q*count+i],&bad),&bad);
                    buf[i].x=t;
                    buf[i].y=0;
                }
                plane(buf,nx,nz,w,1,&bad);
                for (int x=0; x<=2*m; ++x)
                    for (int z=0; z<=2*n; ++z) {
                        int r=((s*(2*m+1)+x)*(2*n+1)+z)*2*k+j;
                        out[r]=buf[x*nz+z].x;
                        out[r+k]=buf[x*nz+z].y;
                    }
            }
    }
    free(u);
    free(buf);
    return bad;
}
