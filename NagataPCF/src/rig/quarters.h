/* Evaluate at one streamwise angle per orbit under x -> -x and
 * x -> x+pi. Split the spanwise midpoint grid under z -> pi-z.
 * This variant uses the same tables, reordered in four or two blocks.
 * The two signed combinations in x cost at most two extra levels.
 */

static int count(int m, int block) {
    if (block==0) return (m+1)/2;
    if (block==1) return (m-1)/2;
    return m/2;
}

static void span_forward(int n, int z, int odd, int d, int j,
                         int k, int t, int r, int at, int width,
                         const double *src, const double *Z, double *dst,
                         double *tmp) {
    int h=(z+1)/2, a=(n+1)/2;
    Z+=odd*h*n;
    double *even=tmp+n*LANES, *other=even+h*LANES;
    for (int q=0; q<n; ++q) {
        const double *u=src+((size_t)q*6*k*2+2*t+(j^(d%2)))*r+at;
        double *v=tmp+((q%2)*a+q/2)*LANES;
        for (int p=0; p<width; ++p) v[p]=sign(d,j)*u[p];
        for (int p=width; p<LANES; ++p) v[p]=0.;
    }
    rows(h,a,1,Z,tmp,even);
    rows(h,n-a,1,Z+h*a,tmp+a*LANES,other);
    for (int q=0; q<h; ++q) {
        for (int p=0; p<LANES; ++p) {
            double e=even[q*LANES+p], o=other[q*LANES+p];
            dst[q*LANES+p]=e+o;
            if (q<z/2) dst[(z-1-q)*LANES+p]=odd ? o-e : e-o;
        }
    }
}

static void span_reverse(int n, int z, int odd, int d, int j,
                         int k, int t, int r, int at, int width,
                         const double *src, const double *Z, double *dst,
                         double *tmp) {
    int h=(z+1)/2, a=(n+1)/2;
    Z+=odd*h*n;
    double *even=tmp+n*LANES, *other=even+h*LANES;
    if (!src) memset(tmp,0,n*LANES*sizeof(double));
    else {
        for (int q=0; q<h; ++q)
            for (int p=0; p<LANES; ++p) {
                double u=src[q*LANES+p];
                double v=q<z/2 ? src[(z-1-q)*LANES+p] : 0.;
                even[q*LANES+p]=odd ? u-v : u+v;
                other[q*LANES+p]=odd ? u+v : u-v;
            }
        rows(a,h,1,Z,even,tmp);
        rows(n-a,h,1,Z+h*a,other,tmp+a*LANES);
    }
    for (int q=0; q<n; ++q) {
        double *u=dst+((size_t)q*3*k*2+2*t+j)*r+at;
        const double *v=tmp+((q%2)*a+q/2)*LANES;
        for (int p=0; p<width; ++p) u[p]=sign(d,j)*v[p];
    }
}

static void to_grid(int m, int n, int x, int z, int mode, int phase,
                    int s, int k, int t, int r, int at, int width,
                    const double *u, const double *X, const double *Z,
                    double *g, double *tmp, double *f) {
    int h=x/2, b=h/2+1, size=z*LANES;
    double *a=tmp+4*size;
    for (int v=0; v<4; ++v) {
        int j=v%2, len=count(m,v);
        for (int i=0; i<len; ++i) {
            int p=v>=2 ? 2*i+1 : 2*(i+j), odd=(mode+p)%2;
            const double *src=u+((size_t)p*n*6+s)*k*2*r;
            span_forward(n,z,odd,phase+odd,j,k,t,r,at,width,src,Z,g+i*size,tmp);
        }
        rows(b,len,z,X,g,a+v*b*size);
        X+=b*len;
    }
    for (int i=0; i<b; ++i) {
        const double *row=a+i*size;
        for (int j=0; j<size; ++j) {
            double e=row[j], l=row[b*size+j];
            double o=row[2*b*size+j], q=row[3*b*size+j];
            f[i*size+j]=(e+l)+(o+q);
            f[(h+i)*size+j]=(e+l)-(o+q);
            if (i && 2*i<h) {
                f[(x-i)*size+j]=(e-l)+(o-q);
                f[(h-i)*size+j]=(e-l)-(o-q);
            }
        }
    }
}

static void from_grid(int m, int n, int x, int z, int mode, int phase,
                      int s, int k, int t, int r, int at, int width,
                      const double *w, const double *X, const double *Z,
                      double *g, double *tmp, double *out) {
    int h=x/2, b=h/2+1, size=z*LANES;
    double *a=tmp+4*size;
    for (int i=0; i<b; ++i) {
        double *row=a+i*size;
        for (int j=0; j<size; ++j) {
            double v=w[i*size+j], l=w[(h+i)*size+j];
            double p=0., q=0.;
            if (i && 2*i<h) {
                p=w[(x-i)*size+j];
                q=w[(h-i)*size+j];
            }
            row[j]=(v+l)+(p+q);
            row[b*size+j]=(v+l)-(p+q);
            row[2*b*size+j]=(v-l)+(p-q);
            row[3*b*size+j]=(v-l)-(p-q);
        }
    }
    for (int v=0; v<4; ++v) {
        int ch=v%2, len=count(m,v);
        rows(len,b,z,X,a+v*b*size,g);
        X+=len*b;
        for (int i=0; i<len; ++i) {
            int p=v>=2 ? 2*i+1 : 2*(i+ch), odd=(mode+p)%2;
            int d=(4-phase-odd)%4, j=ch^(d%2);
            double *dst=out+((size_t)p*n*3+s)*k*2*r;
            span_reverse(n,z,odd,d,j,k,t,r,at,width,g+i*size,Z,dst,tmp);
            if (!p) span_reverse(n,z,odd,d,1-j,k,t,r,at,width,NULL,Z,dst,tmp);
        }
    }
}

/* Apply the common three wall matrices directly to the physical
 * components. Pair the nodes y and -y. For the two horizontal
 * components of a poloidal test, the parity is reversed by d/dy.
 * The final channel map is the real transpose of polarize().
 */
static void project(int k, int r, int at, int width, int source, int pol,
                    const double *x, const double *f, const double *D,
                    double scale, double *target) {
    int h=(k+1)/2;
    double u[150*LANES], y[150*LANES], tmp[150*LANES], rhs[150*LANES];
    x+=source*r+at;
    const double *w=x+4*k*r;
    const double *M=pol ? D+k*h : D;
    for (int i=0; i<h; ++i) {
        int l=k-1-i;
        for (int j=0; j<width; ++j) {
            int a=2*i*r+j, b=2*l*r+j;
            int p=i*LANES+j, q=p+h*LANES;
            double v=f[2*pol]*x[a]+f[2*pol+1]*w[a];
            double z=i==l ? 0. : f[2*pol]*x[b]+f[2*pol+1]*w[b];
            u[p]=v+z;
            u[q]=v-z;
            if (pol) {
                double s=f[4]*x[a+2*k*r];
                double t=i==l ? 0. : f[4]*x[b+2*k*r];
                y[p]=s+t;
                y[q]=s-t;
            }
        }
        for (int j=width; j<LANES; ++j) {
            int p=i*LANES+j, q=p+h*LANES;
            u[p]=u[q]=y[p]=y[q]=0.;
        }
    }
    for (int a=0; a<2; ++a) {
        int len=a ? k-h : h;
        if (pol) {
            rows(len,h,1,M,y+a*h*LANES,tmp);
            rows(len,h,1,M+k*h,u+(1-a)*h*LANES,rhs);
        } else {
            rows(len,h,1,M,u+a*h*LANES,tmp);
        }
        for (int i=0; i<len; ++i)
            for (int j=0; j<width; ++j) {
                int b=i*LANES+j;
                double v=pol ? tmp[b]+rhs[b] : tmp[b];
                target[(2*i+a)*r+at+j]=scale*v;
            }
        M+=len*h;
    }
}

void wall(int m, int n, int k, int r, int anti,
          const double *values, const double *f, const double *D,
          double *out, int id, int threads) {
    size_t span=(size_t)(2*n-1)*k*r;
    for (int job=id; job<m*n; job+=threads) {
        int i=job/n, j=job%n;
        for (int pol=0; pol<2; ++pol) {
            int only=i!=0 && (i%2)==anti;
            if (!j && pol!=only) continue;
            int row=j ? 2*j-pol : 0;
            for (int ch=0; ch<2; ++ch) {
                double *dst=out+(2*i+ch)*span+(size_t)row*k*r;
                if (!i && ch) {
                    memset(dst,0,k*r*sizeof(double));
                    continue;
                }
                int source=i ? ch : (!j ? 1 : pol==anti);
                double scale=!i && !pol && source ? -1. : 1.;
                for (int at=0; at<r; at+=LANES) {
                    int width=r-at;
                    if (width>LANES) width=LANES;
                    project(k,r,at,width,source,pol,values+(size_t)job*6*k*r,
                            f+5*job,D,scale,dst);
                }
            }
        }
    }
}

/* Both sums of squares in one pass. Each thread has five solution rows.
 * The lower band and row operations agree with forward in product.c.
 */
void dual_pair(int m, int n, int k, int r, const double *L, const double *v,
               double *out, int id, int threads) {
    double ring[5][256];
    for (int job=id; job<2*m*n; job+=threads) {
        int b=job/(2*n)*n+job%n;
        double raw=0., value=0.;
        for (int i=0; i<k; ++i) {
            const double *a=L+((size_t)b*k+i)*5;
            const double *x=v+((size_t)job*k+i)*r;
            double *z=ring[i%5];
            for (int p=0; p<r; ++p) {
                z[p]=x[p];
                raw+=x[p]*x[p];
            }
            for (int h=1; h<=4 && h<=i; ++h) {
                const double *old=ring[(i-h)%5];
                for (int p=0; p<r; ++p)
                    z[p]-=a[h]*old[p];
            }
            for (int p=0; p<r; ++p) {
                z[p]/=a[0];
                value+=z[p]*z[p];
            }
        }
        out[2*job]=raw;
        out[2*job+1]=value;
    }
}
